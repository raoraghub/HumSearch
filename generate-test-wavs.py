#!/usr/bin/env python3
"""Generate synthetic hum WAVs for the Hum-to-Song pitch smoke test.

Writes 16-bit PCM mono 16 kHz WAVs of "Twinkle Twinkle Little Star"
(first two phrases: C C G G A A G | F F E E D D C) as a sine with a
couple of harmonics, a little vibrato, realistic note timing and short
articulation gaps between notes — close enough to a real hum to exercise
the CREPE tracker end to end.

Outputs (into test-data/ next to this script's parent dir):
  twinkle-hum.wav             — in C, quarter = 500 ms
  twinkle-hum-transposed.wav  — +4 semitones, 1.3x slower (same stress
                                test the built-in demo uses, but as audio)
"""
import math
import os
import random
import struct
import wave

SR = 16000
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test-data")

# MIDI notes of the first two Twinkle phrases.
TWINKLE = [60, 60, 67, 67, 69, 69, 67, 65, 65, 64, 64, 62, 62, 60]

VIBRATO_RATE_HZ = 5.5   # typical sung vibrato
VIBRATO_DEPTH = 0.004    # +/-0.4% in frequency (~ +/-7 cents)
NOISE_LEVEL = 0.005      # faint white noise, like a room mic


def midi_to_hz(midi: int) -> float:
    return 440.0 * 2.0 ** ((midi - 69) / 12.0)


def render(midis, note_ms: int, gap_ms: int, seed: int = 7) -> list[float]:
    rng = random.Random(seed)
    samples: list[float] = []
    t_global = 0.0
    for midi in midis:
        f0 = midi_to_hz(midi)
        n = int(note_ms * SR / 1000)
        attack = int(0.04 * SR)   # 40 ms attack
        release = int(0.06 * SR)  # 60 ms release
        phase = 0.0
        for i in range(n):
            t = i / SR
            # Vibrato: slow pitch wobble around the target. The phase is
            # INTEGRATED from the instantaneous frequency — computing it as
            # 2*pi*f(t)*t instead would inject a spurious FM sweep that
            # grows through the note (a bug the first version of this
            # script had, and CREPE quite rightly tracked it).
            vib = 1.0 + VIBRATO_DEPTH * math.sin(2 * math.pi * VIBRATO_RATE_HZ * (t_global + t))
            phase += 2 * math.pi * f0 * vib / SR
            # Fundamental + 2nd/3rd harmonics, like a voice.
            s = (math.sin(phase)
                 + 0.35 * math.sin(2 * phase)
                 + 0.15 * math.sin(3 * phase))
            # Amplitude envelope: attack, sustain, release.
            env = min(1.0, i / attack) if i < attack else 1.0
            if i > n - release:
                env *= (n - i) / release
            s = 0.55 * env * s + rng.uniform(-NOISE_LEVEL, NOISE_LEVEL)
            samples.append(s)
            t_global += 1 / SR
        # Articulation gap: silence between notes (lets the segmenter
        # split repeated notes of the same pitch).
        samples.extend([0.0] * int(gap_ms * SR / 1000))
        t_global += gap_ms / 1000
    return samples


def write_wav(path: str, samples: list[float]) -> None:
    peak = max(abs(s) for s in samples) or 1.0
    scale = 0.85 / peak  # normalise to -0.85..0.85, leave headroom
    frames = b"".join(
        struct.pack("<h", int(max(-1.0, min(1.0, s * scale)) * 32767))
        for s in samples)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(frames)
    print(f"{path}: {len(samples)} samples, {len(samples) / SR:.2f}s")


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    write_wav(os.path.join(OUT_DIR, "twinkle-hum.wav"),
              render(TWINKLE, note_ms=500, gap_ms=40))
    # Transposed +4 semitones and 1.3x slower.
    write_wav(os.path.join(OUT_DIR, "twinkle-hum-transposed.wav"),
              render([m + 4 for m in TWINKLE], note_ms=650, gap_ms=52))


if __name__ == "__main__":
    main()
