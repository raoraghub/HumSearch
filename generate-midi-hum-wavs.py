#!/usr/bin/env python3
"""Generate synthetic hum WAVs from melodies extracted by the CLI.

Reads the `midi <file>` command's "Melody notes" output (so the hum is
built from exactly what the C# parser extracted), takes the first 14
notes, transposes +4 semitones and slows 1.3x — the same stress test the
built-in demo uses — and renders them with the same voice model as
generate-test-wavs.py (sine + 2nd/3rd harmonics, vibrato, articulation
gaps).

Outputs (into test-data/):
  elise-hum.wav    — Für Elise opening, +4 semitones, 1.3x slower
  mozart-hum.wav   — Mozart Sonata K.545 1st mvt opening, same treatment
                     (control: humming this must NOT rank Für Elise #1)
"""
import importlib.util
import math
import os
import random
import re
import struct
import subprocess
import sys
import wave

HERE = os.path.dirname(os.path.abspath(__file__))
SR = 16000
OUT_DIR = os.path.join(HERE, "test-data")
NOTE_RE = re.compile(r"([A-G]#?)(\d+)\((\d+)ms\)")
SEMITONES = {"C": 0, "C#": 1, "D": 2, "D#": 3, "E": 4, "F": 5,
             "F#": 6, "G": 7, "G#": 8, "A": 9, "A#": 10, "B": 11}

# Reuse the voice model (midi_to_hz, write_wav) from generate-test-wavs.py.
spec = importlib.util.spec_from_file_location(
    "gen_test_wavs", os.path.join(HERE, "generate-test-wavs.py"))
gen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gen)


def midi_notes_from_cli(mid_path: str, count: int = 14) -> list[tuple[int, int]]:
    """Run the CLI's `midi` command and parse its melody-notes section."""
    env = dict(os.environ)
    env["PATH"] = os.path.expanduser("~/.dotnet") + os.pathsep + env["PATH"]
    out = subprocess.run(
        ["dotnet", "run", "--project", "src/HumToSong.Cli", "--no-build",
         "--", "midi", mid_path],
        cwd=HERE, capture_output=True, text=True, env=env, check=True).stdout
    in_notes = False
    notes: list[tuple[int, int]] = []
    for line in out.splitlines():
        if line.startswith("Melody notes"):
            in_notes = True
            continue
        if in_notes:
            if not line.strip():
                break
            for name, octave, dur in NOTE_RE.findall(line):
                notes.append((12 * (int(octave) + 1) + SEMITONES[name], int(dur)))
    if len(notes) < count:
        raise SystemExit(f"only {len(notes)} notes parsed from {mid_path}")
    return notes[:count]


def render_notes(notes: list[tuple[int, int]], gap_ms: int, seed: int = 7) -> list[float]:
    """Same voice as generate-test-wavs.render, but per-note durations."""
    rng = random.Random(seed)
    samples: list[float] = []
    t_global = 0.0
    for midi, note_ms in notes:
        f0 = gen.midi_to_hz(midi)
        n = int(note_ms * SR / 1000)
        attack = int(0.04 * SR)
        release = int(0.06 * SR)
        phase = 0.0
        for i in range(n):
            t = i / SR
            vib = 1.0 + gen.VIBRATO_DEPTH * math.sin(
                2 * math.pi * gen.VIBRATO_RATE_HZ * (t_global + t))
            phase += 2 * math.pi * f0 * vib / SR
            s = (math.sin(phase)
                 + 0.35 * math.sin(2 * phase)
                 + 0.15 * math.sin(3 * phase))
            env = min(1.0, i / attack) if i < attack else 1.0
            if i > n - release:
                env *= (n - i) / release
            s = 0.55 * env * s + rng.uniform(-gen.NOISE_LEVEL, gen.NOISE_LEVEL)
            samples.append(s)
            t_global += 1 / SR
        samples.extend([0.0] * int(gap_ms * SR / 1000))
        t_global += gap_ms / 1000
    return samples


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    for mid_file, out_name in [
            ("midi-library/elise.mid", "elise-hum.wav"),
            ("midi-library/mz_545_1.mid", "mozart-hum.wav")]:
        notes = midi_notes_from_cli(mid_file)
        print(f"{mid_file}: first 14 melody notes: "
              + " ".join(f"{m}({d}ms)" for m, d in notes))
        hummed = [(m + 4, int(d * 1.3)) for m, d in notes]
        gen.write_wav(os.path.join(OUT_DIR, out_name),
                      render_notes(hummed, gap_ms=52))


if __name__ == "__main__":
    main()
