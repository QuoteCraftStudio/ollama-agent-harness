#!/usr/bin/env python
"""Bridge script: pywhispercpp transcription for the harness.

Reads a WAV file path from argv[1], prints the transcription to stdout.
Audio is decoded and resampled to 16 kHz mono float32 before transcription,
because pywhispercpp rejects anything that is not already 16 kHz.

Usage:
    python scripts/jarvis_whisper.py path/to/audio.wav
"""

import os
import sys
import wave

TARGET_RATE = 16000


def load_audio_16k(wav_path: str):
    """Return mono float32 samples at 16 kHz."""
    import numpy as np

    with wave.open(wav_path, "rb") as wf:
        rate = wf.getframerate()
        channels = wf.getnchannels()
        width = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())

    if width == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif width == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 4:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"unsupported sample width: {width}")

    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)

    if rate != TARGET_RATE and data.size:
        from math import gcd

        from scipy.signal import resample_poly

        g = gcd(int(rate), TARGET_RATE)
        data = resample_poly(data, TARGET_RATE // g, int(rate) // g).astype(np.float32)

    return np.ascontiguousarray(data, dtype=np.float32)


def main() -> int:
    if len(sys.argv) < 2:
        sys.stderr.write("usage: jarvis_whisper.py <wav-file>\n")
        return 2

    wav_path = sys.argv[1]
    if not os.path.isfile(wav_path):
        sys.stderr.write(f"file not found: {wav_path}\n")
        return 2

    try:
        from pywhispercpp.model import Model
    except ImportError as exc:
        # Print enough context to diagnose "works in shell, fails in server"
        # cases caused by Microsoft Store Python sandboxing or PATH ordering.
        sys.stderr.write(
            "pywhispercpp not installed for "
            + sys.executable
            + " (error: " + str(exc) + "). "
            + "site-packages: " + ";".join(sys.path[:4])
            + ". Run: " + sys.executable + " -m pip install pywhispercpp\n"
        )
        return 3

    # Model name: 'base.en' for English, 'base' for multilingual, 'small.en'
    # for higher quality. The model auto-downloads on first use.
    model_name = os.environ.get("HARNESS_WHISPER_MODEL_NAME", "base.en")

    try:
        audio = load_audio_16k(wav_path)
        if audio.size == 0:
            sys.stderr.write("empty audio\n")
            return 1
        model = Model(
            model_name,
            n_threads=os.cpu_count() or 4,
            print_realtime=False,
            print_progress=False,
        )
        segments = model.transcribe(audio)
        text = " ".join(seg.text.strip() for seg in segments).strip()
        sys.stdout.write(text)
        return 0
    except Exception as exc:  # noqa: BLE001
        sys.stderr.write(f"transcription failed: {exc}\n")
        return 1


if __name__ == "__main__":
    sys.exit(main())
