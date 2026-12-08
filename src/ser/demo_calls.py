"""Synthetic demo calls for the UI (English text-to-speech, Windows only).

Short operator/patient dialogues: two bookings (next week; in three weeks, with
the patient's age) and a call with signs of a critical condition. Speech is synthetic and neutral in tone, so these
calls exercise the transcript side of the analysis; the voice side is better
tried with real recordings or the microphone. Each call is passed through the
simulated telephone channel.

Run:  python -m ser.demo_calls        (writes data/demo/*.wav)
"""
from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from ser.augment import telephone
from ser.data import SAMPLE_RATE, load_audio

OPERATOR, PATIENT = "Microsoft David Desktop", "Microsoft Zira Desktop"
CALLS = {
    "routine_booking": [
        (OPERATOR, "Good morning, City Clinic, how can I help you?"),
        (PATIENT, "Hello. I would like to book an appointment with my family doctor next week. "
                  "My phone number is plus 380 67 123 45 67."),
        (OPERATOR, "Of course. Is Tuesday at ten in the morning convenient?"),
        (PATIENT, "Yes, Tuesday works for me. Thank you very much."),
    ],
    "long_booking": [
        (OPERATOR, "Good morning, City Clinic, how can I help you?"),
        (PATIENT, "Hello. I would like to book a visit to a cardiologist. I am 62 years old."),
        (OPERATOR, "The nearest free appointment is in three weeks, on Friday at ten in the morning."),
        (PATIENT, "That is fine, please book it. Thank you."),
    ],
    "urgent_symptoms": [
        (OPERATOR, "Good afternoon, City Clinic."),
        (PATIENT, "Hello, I am calling about my father. He has strong chest pain and he can't breathe properly."),
        (OPERATOR, "How long has this been going on?"),
        (PATIENT, "About twenty minutes. His left arm is numb and he is very pale. What should we do?"),
    ],
}
TOOL = Path(__file__).resolve().parents[2] / "tools" / "tts_lines.ps1"


def synthesise(lines: list[tuple[str, str]], pause_s: float = 0.6) -> np.ndarray:
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / "lines.txt"
        script.write_text("\n".join(f"{v}|{t}" for v, t in lines), encoding="utf-8")
        subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(TOOL),
                        "-Lines", str(script), "-OutDir", tmp], check=True)
        gap = np.zeros(int(pause_s * SAMPLE_RATE), dtype=np.float32)
        parts = []
        for wav in sorted(Path(tmp).glob("*.wav")):
            parts += [load_audio(wav), gap]
    return np.concatenate(parts)


def main() -> None:
    out = Path("data/demo")
    out.mkdir(parents=True, exist_ok=True)
    for i, (name, lines) in enumerate(CALLS.items()):
        wave = telephone(synthesise(lines), SAMPLE_RATE, 25.0, seed=i)
        sf.write(out / f"{name}.wav", wave, SAMPLE_RATE)
        print(f"{name}: {len(wave) / SAMPLE_RATE:.1f} s")


if __name__ == "__main__":
    main()
