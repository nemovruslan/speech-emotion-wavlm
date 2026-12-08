"""Web UI for the exported model: upload or record speech, see the emotion.

Run:  streamlit run src/ser/app.py      (from the project root)
"""
from __future__ import annotations

import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ser.augment import telephone                                    # noqa: E402
from ser.data import EMOTIONS, SAMPLE_RATE, load_audio, parse_name   # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts"
SAMPLES = ROOT / "data" / "raw" / "ravdess"
MODELS = {"int8 (76 MB, fastest)": "emotion_int8.onnx", "float32 (199 MB)": "emotion_fp32.onnx"}
MAX_SECONDS = 30


@st.cache_resource
def session(name: str) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    return ort.InferenceSession(str(ARTIFACTS / name), opts, providers=["CPUExecutionProvider"])


@st.cache_data
def sample_paths() -> list[str]:
    return [str(p.relative_to(SAMPLES)) for p in sorted(SAMPLES.rglob("*.wav"))]


def classify(sess: ort.InferenceSession, wave: np.ndarray) -> tuple[np.ndarray, float]:
    """Class probabilities and inference time in ms."""
    t0 = time.perf_counter()
    logits = sess.run(None, {"waveform": wave[None]})[0][0]
    ms = (time.perf_counter() - t0) * 1000
    e = np.exp(logits - logits.max())
    return e / e.sum(), ms


def wav_bytes(wave: np.ndarray) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, wave, SAMPLE_RATE, format="WAV")
    return buf.getvalue()


def show(title: str, wave: np.ndarray, sess: ort.InferenceSession, labels: list[str],
         truth: str | None) -> None:
    probs, ms = classify(sess, wave)
    order = np.argsort(-probs)
    top = labels[order[0]]
    st.subheader(title)
    st.audio(wav_bytes(wave), format="audio/wav")
    verdict = "" if truth is None else ("  ✓" if top == truth else f"  ✗ (true: {truth})")
    st.markdown(f"### {top} · {probs[order[0]]:.0%}{verdict}")
    for k in order:
        st.progress(float(probs[k]), text=f"{labels[k]} — {probs[k]:.1%}")
    st.caption(f"{len(wave) / SAMPLE_RATE:.1f} s of audio, {ms:.0f} ms inference on CPU")


def main() -> None:
    st.set_page_config(page_title="Speech emotion recognition", page_icon="🎙", layout="wide")
    st.title("Speech emotion recognition")
    st.caption("WavLM cut at layer 6 + MLP head, ONNX Runtime on CPU. Trained on acted English speech "
               "(RAVDESS); expect lower accuracy on spontaneous speech and other languages.")

    available = {k: v for k, v in MODELS.items() if (ARTIFACTS / v).exists()}
    if not available:
        st.error("No model in artifacts/. Run `python -m ser.export_onnx` first.")
        return
    labels = json.loads((ARTIFACTS / "labels.json").read_text("utf-8")) \
        if (ARTIFACTS / "labels.json").exists() else EMOTIONS

    with st.sidebar:
        st.header("Settings")
        model = st.radio("Model", list(available))
        compare = st.checkbox("Compare with telephone channel", value=True,
                              help="Also classify the same clip passed through a simulated phone line: "
                                   "300–3400 Hz, 8 kHz, 8-bit mu-law, noise at 20 dB SNR.")
        sources = ["Upload a file", "Record from microphone"]
        if SAMPLES.exists():
            sources.insert(0, "RAVDESS sample")
        source = st.radio("Audio source", sources)

    audio, truth = None, None
    if source == "RAVDESS sample":
        rel = st.selectbox("Clip (actors 1, 2, 13, 14 were not used to train this model)", sample_paths())
        audio = SAMPLES / rel
        truth = EMOTIONS[parse_name(audio).emotion]
    elif source == "Upload a file":
        audio = st.file_uploader("WAV, FLAC or OGG, a few seconds of speech", type=["wav", "flac", "ogg"])
    else:
        audio = st.audio_input("Say a phrase and stop the recording")
    if audio is None:
        st.info("Choose a clip to classify.")
        return

    try:
        wave = load_audio(audio)
    except (sf.LibsndfileError, RuntimeError) as ex:
        st.error(f"Cannot read this audio: {ex}")
        return
    if len(wave) < SAMPLE_RATE // 2:
        st.warning("The clip is shorter than 0.5 s.")
        return
    if len(wave) > MAX_SECONDS * SAMPLE_RATE:
        st.warning(f"Only the first {MAX_SECONDS} s are used.")
        wave = wave[:MAX_SECONDS * SAMPLE_RATE]

    sess = session(available[model])
    if compare:
        left, right = st.columns(2)
        with left:
            show("Original", wave, sess, labels, truth)
        with right:
            show("Telephone channel", telephone(wave, SAMPLE_RATE, 20.0, seed=0), sess, labels, truth)
    else:
        show("Result", wave, sess, labels, truth)


main()
