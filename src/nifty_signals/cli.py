"""Command line for research and operations.

    nifty-signals ingest      --timeframes 1d,1h --limit 120
    nifty-signals backtest    --timeframe 1d --models persistence,logistic,lightgbm
    nifty-signals train       --timeframe 1d
    nifty-signals signals     --timeframe 1d --top 10
    nifty-signals coverage    --timeframe 1d
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger("yfinance").setLevel(logging.CRITICAL)


def cmd_ingest(args) -> int:
    from .config import load_settings
    from .pipeline import ingest

    settings = load_settings(args.data_dir)
    reports = ingest(settings, args.timeframes.split(","), limit=args.limit)
    for r in reports:
        print(r)
    return 0


def cmd_coverage(args) -> int:
    from .config import load_settings
    from .data import BarStore

    store = BarStore(load_settings(args.data_dir))
    cov = store.coverage(args.timeframe)
    if len(cov) == 0:
        print(f"no bars stored for {args.timeframe}; run `ingest` first")
        return 1
    print(f"{len(cov)} symbols, {int(cov['bars'].sum())} bars")
    print(f"span {cov['first'].min().date()} -> {cov['last'].max().date()}")
    print(f"median bars per symbol: {int(cov['bars'].median())}")
    thin = cov[cov["bars"] < cov["bars"].median() * 0.5]
    if len(thin):
        print(f"{len(thin)} symbols with unusually little history: "
              f"{', '.join(thin['symbol'].head(10))}")
    return 0


def cmd_backtest(args) -> int:
    from .backtest.engine import compare_models
    from .config import load_settings
    from .pipeline import build_training_frame

    settings = load_settings(args.data_dir)
    frame, cols = build_training_frame(settings, args.timeframe)
    print(f"frame {frame.shape}, {len(cols)} features, "
          f"{frame['symbol'].nunique()} symbols, "
          f"{frame['timestamp'].min().date()} -> {frame['timestamp'].max().date()}")

    table, results = compare_models(
        frame, cols, args.timeframe,
        models=tuple(args.models.split(",")),
        max_folds=args.max_folds, top_k=args.top_k, notional=args.notional,
    )
    if len(table) == 0:
        print("every model failed; see the log")
        return 1

    show = ["model", "auc", "precision_at_10", "base_rate", "net_sharpe",
            "hit_rate", "net_mean_return", "n_trades", "folds",
            "mean_fold_auc", "folds_auc_above_half"]
    show = [c for c in show if c in table.columns]
    print("\n" + table[show].round(4).to_string(index=False))

    best = table.loc[table["net_sharpe"].idxmax()] if "net_sharpe" in table else None
    if best is not None:
        _verdict(table)

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(out, index=False)
        for name, res in results.items():
            res.per_fold.to_csv(out.with_name(f"{out.stem}_{name}_folds.csv"), index=False)
        print(f"\nwritten to {out} (+ per-fold detail)")
    return 0


def _verdict(table: pd.DataFrame) -> None:
    """State plainly whether the model cleared its baselines. No spin."""
    rows = table.set_index("model")
    if "lightgbm" not in rows.index:
        return
    lgbm = rows.loc["lightgbm"]
    print("\n--- verdict ---")
    for baseline in ("persistence", "logistic"):
        if baseline not in rows.index:
            continue
        b = rows.loc[baseline]
        beat_auc = lgbm["auc"] > b["auc"]
        print(f"vs {baseline:12}: AUC {lgbm['auc']:.4f} vs {b['auc']:.4f} "
              f"-> {'beats' if beat_auc else 'DOES NOT BEAT'}")
    sharpe = lgbm.get("net_sharpe", float("nan"))
    if pd.isna(sharpe) or sharpe <= 0:
        print(f"net-of-cost Sharpe {sharpe:.3f}: the edge does not survive costs. "
              f"Report this, do not tune around it.")
    else:
        print(f"net-of-cost Sharpe {sharpe:.3f}: positive. Check fold stability "
              f"({int(lgbm.get('folds_auc_above_half', 0))}/{int(lgbm.get('folds', 0))} "
              f"folds above 0.5 AUC) before believing it.")


def cmd_train(args) -> int:
    import pickle

    from .config import load_settings
    from .models import build_model
    from .pipeline import build_training_frame

    settings = load_settings(args.data_dir)
    frame, cols = build_training_frame(settings, args.timeframe)
    model = build_model(args.model)
    weights = frame["weight"] if "weight" in frame.columns else None
    model.fit(frame[cols], frame["label"], sample_weight=weights)

    path = settings.models_dir / f"{args.timeframe}_{args.model}.pkl"
    with open(path, "wb") as fh:
        pickle.dump({"model": model, "features": cols,
                     "trained_through": str(frame["timestamp"].max()),
                     "n_rows": len(frame)}, fh)
    print(f"trained on {len(frame)} rows through {frame['timestamp'].max().date()}")
    print(f"saved to {path}")
    if hasattr(model, "importances"):
        print("\ntop features:")
        print(model.importances(15).to_string())
    return 0


def cmd_signals(args) -> int:
    from .config import load_settings
    from .service.inference import generate_signals

    settings = load_settings(args.data_dir)
    out = generate_signals(settings, args.timeframe, model_name=args.model,
                           top_k=args.top, symbols=_symbols(args))
    if len(out) == 0:
        print("no signals: the guard refused, or no model is trained yet")
        return 1
    cols = [c for c in ["rank", "symbol", "score", "close", "as_of", "why"]
            if c in out.columns]
    print(out[cols].to_string(index=False))
    if args.json:
        print(json.dumps(out.to_dict(orient="records"), default=str, indent=2))
    return 0


def _symbols(args) -> list[str] | None:
    return args.symbols.split(",") if getattr(args, "symbols", None) else None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="nifty-signals",
                                 description="Nifty 500 multi-timeframe signal engine")
    ap.add_argument("--data-dir", default=None, help="defaults to ./data")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("ingest", help="download and store bars")
    p.add_argument("--timeframes", default="1d")
    p.add_argument("--limit", type=int, default=None, help="first N symbols only")
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("coverage", help="what history is on disk")
    p.add_argument("--timeframe", default="1d")
    p.set_defaults(func=cmd_coverage)

    p = sub.add_parser("backtest", help="walk-forward the model ladder")
    p.add_argument("--timeframe", default="1d")
    p.add_argument("--models", default="persistence,logistic,lightgbm")
    p.add_argument("--max-folds", type=int, default=None)
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--notional", type=float, default=100_000.0)
    p.add_argument("--out", default=None, help="write results CSV here")
    p.set_defaults(func=cmd_backtest)

    p = sub.add_parser("train", help="fit a model on all stored history")
    p.add_argument("--timeframe", default="1d")
    p.add_argument("--model", default="lightgbm")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("signals", help="rank symbols right now")
    p.add_argument("--timeframe", default="1d")
    p.add_argument("--model", default="lightgbm")
    p.add_argument("--top", type=int, default=10)
    p.add_argument("--symbols", default=None)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_signals)

    args = ap.parse_args(argv)
    _setup_logging(args.verbose)
    try:
        return args.func(args)
    except Exception as exc:
        logging.getLogger(__name__).error("%s", exc)
        if args.verbose:
            raise
        return 1


if __name__ == "__main__":
    sys.exit(main())
