# Arrhythmia Classifier: live on unseen patients

Static web demo for an ML course project at Thapar Institute of Engineering and Technology.
The trained CNN-BiLSTM-attention network runs in the browser (plain JavaScript in a Web Worker)
on real MIT-BIH recordings. Each patient is read by the patient-wise cross-validation model
that never saw them in training.

No build step: serve the folder as static files (`python -m http.server`), or deploy it to Vercel as is.

Tanishq Sharma (1024030570). For education only, not for medical use.
