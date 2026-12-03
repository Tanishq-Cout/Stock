importScripts('model.js');
let model = null;
onmessage = e => {
  const m = e.data;
  if (m.type === 'load') { model = ECGNet.loadWeights(m.buffer, m.spec); postMessage({ type: 'ready', job: m.job }); return; }
  if (m.type === 'run') {
    const t0 = performance.now();
    for (const b of m.beats) {
      const x = ECGNet.prepBeat(b.raw, m.rows);
      const out = ECGNet.forward(model, x, b.rr);
      postMessage({ type: 'beat', job: m.job, i: b.i, probs: out.probs, attention: out.attention, input: Array.from(x) });
    }
    postMessage({ type: 'done', job: m.job, ms: performance.now() - t0 });
  }
};
