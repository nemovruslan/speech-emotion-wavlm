# Speech emotion recognition with WavLM, built for CPU

**Live demo: https://clinic-call-assistant.vercel.app** (always on; the page embeds the app, which runs in Docker
on an ARM VM, see `Dockerfile.ui`). Mirror: https://clinic-call-assistant.streamlit.app (sleeps when idle).

**Demo app: a clinic call assistant** (`run_ui.bat` or `streamlit run src/ser/app.py`, Ukrainian / English UI):

- *Call analysis*: Whisper transcribes a patient's call into timed phrases, the compressed WavLM model rates
  the tone of voice of every phrase, a lexicon in five languages (uk, ru, en, pl, de) finds signs of critical
  conditions (chest pain, breathlessness, stroke signs, bleeding, loss of consciousness, suicidal thoughts,
  severe allergy, high fever); words and voice are fused into a routine / attention / doctor-needed alert
  with reasons and advice for the operator. Phones, dates, e-mails and long numbers are masked
  (`src/ser/call.py`).
- *Will the patient come*: no-show risk with LightGBM on 110k public appointments, with per-patient
  factor contributions (`src/ser/noshow.py`, results below).
- *From call to forecast*: rules find the patient's age and the agreed visit date in the transcript
  ("I am 62", "in three weeks, on Friday", "на 18 грудня"); the call tab shows the no-show risk for
  that appointment and fills the forecast form (`src/ser/booking.py`).
- *Voice emotions*: one clip, clean vs simulated telephone line.

Demo calls are synthesised with Windows text-to-speech (`python -m ser.demo_calls`); the tone of a
synthetic voice is not rated, because the emotion model has never heard one.


Emotion recognition from speech on top of a frozen [WavLM](https://huggingface.co/microsoft/wavlm-base-plus)
encoder, with the questions that matter for a call-centre setting:

1. Which encoder layer carries emotion, and can the layers above it be dropped?
2. How much does a model trained on studio audio lose on telephone audio, and does
   telephone augmentation fix it?
3. How small and fast can the model be made for CPU inference (layer cut, ONNX, int8)?

Every experiment is tracked in MLflow; all numbers are speaker-independent.

## Results

Data: RAVDESS speech, 1440 clips, 24 actors, 8 emotions (the `neutral` class has half as
many clips as the others, so the loss is class-weighted and the main metric is UAR,
unweighted average recall). Protocol: 6 folds, 4 actors (2 male, 2 female) held out per
fold, no actor in train and test at once; mean ± std over 5 seeds (3 for the baseline).

| Model | UAR, clean | UAR, telephone |
|---|---|---|
| Log-mel statistics + LightGBM (baseline) | 0.370 ± 0.004 | 0.123 ± 0.001 |
| WavLM layer 12 (last) + MLP head | 0.630 | 0.251 |
| WavLM learned mixture of all layers + MLP head | 0.746 ± 0.002 | 0.308 ± 0.029 |
| WavLM layer 6 + MLP head | 0.761 ± 0.003 | 0.345 ± 0.023 |
| **WavLM layer 6 + MLP head, telephone augmentation** | **0.769 ± 0.004** | **0.733 ± 0.005** |

"Telephone" is a simulated narrow-band channel: 300–3400 Hz band-pass, 8 kHz, 8-bit
mu-law (G.711-like), line noise at 20 dB SNR (`src/ser/augment.py`). Chance level is 0.125.

Findings:

- Emotion is encoded in the middle of the encoder: UAR grows from layer 0 (0.52) to
  layer 6 (0.76) and falls to 0.63 at layer 12. The upper six transformer blocks can be
  removed without loss, which halves the encoder.
- A model trained on studio audio is close to useless on telephone audio (0.345).
  Adding the telephone view of the training speakers restores it to 0.733 and does not
  hurt clean audio.
- The layer was chosen on the same folds it is reported on, so 0.761 is slightly
  optimistic; layers 5–7 differ by about 0.02.

### Compression for CPU

End-to-end models (waveform in, emotion out) on 240 clips of 4 held-out actors, mean clip
3.6 s, 4 CPU threads:

| Variant | Size | Latency per clip (median) | UAR, clean | UAR, telephone |
|---|---|---|---|---|
| Full 12-layer encoder, PyTorch (timing only) | 360 MB (checkpoint) | 307 ms | – | – |
| Cut at layer 6, PyTorch | – | 219 ms | 0.723 | 0.719 |
| Cut at layer 6, ONNX float32 | 199 MB | 168 ms | 0.723 | 0.719 |
| Cut at layer 6, ONNX int8 (dynamic quantization) | 76 MB | 148 ms | 0.742 | 0.688 |

The ONNX model reproduces PyTorch exactly; int8 quantization of the linear layers makes
the file 2.6 times smaller and changes UAR by ±0.03 on this small test set (240 clips, so
one clip is 0.4 points). Overall: 4.7 times smaller and 2.1 times faster than the full
encoder, about 25 times faster than real time on a 4-core CPU.

### No-show prediction

Data: Medical Appointment No Shows (OpenML 43439, CC BY-NC-SA 4.0), 110,516 appointments, about 20 %
no-shows. Temporal validation: trained on appointments before 30.05.2016 (75,275), tested on the last
8 appointment days (35,241). Patient history counts only appointments that had already taken place when
the new one was booked (tested in `tests/test_noshow.py`).

| Model | ROC-AUC | PR-AUC (base rate 0.186) | No-shows caught in the riskiest 20 % |
|---|---|---|---|
| Logistic regression, balanced | 0.687 | 0.308 | 35 % |
| LightGBM | **0.749** | 0.374 | 39 % |
| LightGBM, class-weighted | 0.749 | 0.374 | 39 % |

Class weighting does not change the ranking; the unweighted model is kept because its probabilities
stay calibrated for the UI.

## Reproduce

```bash
python -m venv .venv && .venv/Scripts/activate      # or source .venv/bin/activate
pip install -r requirements.txt
# RAVDESS speech: https://zenodo.org/records/1188976 -> Audio_Speech_Actors_01-24.zip
# unzip to data/raw/ravdess
export PYTHONPATH=src
python -m ser.features --condition clean        # cache WavLM layer embeddings (~15 min on CPU)
python -m ser.features --condition telephone
python -m ser.train                             # all experiments, logged to MLflow
python -m ser.export_onnx                       # layer cut, ONNX, int8, latency report
python -m ser.predict path/to/clip.wav          # inference with ONNX Runtime only
python -m ser.noshow                           # no-show model (data: OpenML 43439 -> data/raw/noshow/noshow.arff)
python -m ser.demo_calls                       # synthetic demo calls (Windows TTS)
streamlit run src/ser/app.py                    # web UI: sample, upload or microphone
mlflow ui --backend-store-uri sqlite:///mlflow.db
pytest
```

Inference image without PyTorch: `docker build -t ser . && docker run --rm -v "$PWD/clips:/clips" ser /clips/a.wav`

## Layout

| File | Purpose |
|---|---|
| `src/ser/data.py` | manifest, audio loading, speaker-independent folds, class weights |
| `src/ser/augment.py` | telephone channel simulation |
| `src/ser/features.py` | WavLM layer embeddings and log-mel baseline features, cached |
| `src/ser/model.py` | classification head, end-to-end network with the encoder cut |
| `src/ser/train.py` | experiments with MLflow tracking |
| `src/ser/export_onnx.py` | ONNX export, quantization, accuracy and latency comparison |
| `src/ser/predict.py` | inference CLI |
| `src/ser/app.py` | Streamlit UI, Ukrainian / English (`run_ui.bat` on Windows) |
| `src/ser/call.py` | call analysis: Whisper phrases, tone of voice, warning words, PII masking, alert |
| `src/ser/noshow.py` | no-show prediction with temporal validation |
| `src/ser/booking.py` | age and visit date from a call transcript (uk, en, ru rules) |
| `src/ser/demo_calls.py`, `tools/tts_lines.ps1` | synthetic demo calls |
| `tests/` | unit tests |

## Limitations and next steps

- RAVDESS is acted speech of 24 North American actors reading two sentences; numbers will
  not transfer to spontaneous calls. The telephone channel is simulated, not recorded.
- The encoder is frozen. Fine-tuning the lower six blocks and distilling them into a
  smaller student are the natural next steps, as is static quantization of the
  convolutional front end, which now dominates the latency.

Data licence: RAVDESS is CC BY-NC-SA 4.0 (Livingstone & Russo, 2018) and is not
redistributed here.
