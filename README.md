# HumToSong Starter

A runnable starting point for the query-by-humming app (see
`../hum-to-song-dotnet-sketch.md` for the full design).

## What's inside

- `src/HumToSong.Core/` — the engine:
  - `CrepePitchTracker` — real CREPE (tiny) pitch tracking via
    `Microsoft.ML.OnnxRuntime` (build-order step 1, done Dec 7, 2026)
  - `WavLoader` — dependency-free WAV reader (PCM/float, any rate or
    channel count → mono 16 kHz float)
  - `NoteSegmenter` — pitch track → discrete notes (median smoothing,
    80 ms minimum note, vibrato-resistant boundary rule)
  - `Contour` — notes → interval/duration-ratio contour (key- and
    tempo-independent)
  - `DtwMatcher` — subsequence DTW ranking against a melody library
  - `MelodyLibrary` — 6 built-in tunes so the matcher is testable now
  - `MidiFileParser` — dependency-free Standard MIDI File parser
    (format 0/1, running status, tempo map, track names)
  - `MidiLibrary` — melody-track heuristic + `.mid` folder loader
    (sketch §4: name → highest average pitch → most notes in vocal
    range 55–84; the pick is logged per file)
  - `IPitchTracker` — the pitch-tracker interface `CrepePitchTracker`
    implements
- `src/HumToSong.Cli/` — console app: built-in smoke tests, a
  `notes` command, a `hum <file.wav>` command, and a `midi` command
- `midi-library/` — 10 public-domain MIDI songs (see below)
- `test-data/` — synthetic hum WAVs (see below) + the generator scripts

## Run it (needs .NET 8 SDK)

```bash
cd HumToSong.Starter
dotnet run --project src/HumToSong.Cli
```

You should see both tests PASS:

1. **Segmentation** — synthetic pitch frames for Twinkle Twinkle come back
   as the right notes.
2. **Matcher** — Twinkle hummed 4 semitones sharp and 1.3x slower still
   ranks #1. That's the whole point of the contour representation.

Try your own melody:

```bash
dotnet run --project src/HumToSong.Cli -- notes "C5:1 C5:1 G5:1 G5:1 A5:1 A5:1 G5:2"
```

## Hum a real WAV file

```bash
dotnet run --project src/HumToSong.Cli -- hum test-data/twinkle-hum.wav
```

This loads the WAV, runs the CREPE tracker, segments notes, builds the
contour, and prints the top-5 ranking against the built-in library.
Add `--frames` to also dump the raw per-frame pitch track (time, Hz,
confidence) — useful when the segmentation looks wrong.

The CREPE model is found in this order: `--model <path>`, the
`CREPE_MODEL_PATH` env var, then a search upwards from the working
directory / app directory for `models/crepe-tiny.onnx`.

## Hum against the MIDI library

```bash
dotnet run --project src/HumToSong.Cli -- hum test-data/elise-hum.wav --midi midi-library/
```

This ranks the hum against the 6 built-in tunes **plus** every `.mid`
in the folder, and prints which track the heuristic picked per file.
Without `--midi` it ranks against the built-in tunes only.

Inspect what the parser extracts from one file:

```bash
dotnet run --project src/HumToSong.Cli -- midi midi-library/elise.mid
```

This prints the format, every track (name, note count, channels), the
picked melody track and why, then the melody notes and contour.

### The model

- **File:** `../models/crepe-tiny.onnx` — 1,963,228 bytes (1.87 MiB)
- **Source:** https://huggingface.co/FredrikKarlssonSpeech/torchcrepe-onnx
  (`onnx/tiny.onnx`, fp32)
- **SHA-256:** `48130a2e69a5f7ebfdfbd680a85a41dda9dffc9ce810f64481e0c6269ee5661b`
- **License:** MIT — weights from marl/crepe (Kim et al., ICASSP 2018),
  PyTorch port by maxrmorrison/torchcrepe; this is an unmodified
  re-export of the upstream `tiny` checkpoint, only the serialization
  format changed.
- **What it is:** CREPE tiny, a 6-layer CNN (0.49M params). Input is
  `[N, 1024]` float32 frames (16 kHz, 64 ms windows, 10 ms hop),
  output is `[N, 360]` pitch-bin activations (20 cents apart,
  ~31.7 Hz–2012 Hz). The tracker frames the audio itself (512-sample
  zero pad each side so frame *i* is centred at *i* × 10 ms),
  normalises each frame to zero mean / unit variance (torchcrepe's
  `preprocess`), and decodes by argmax → cents → Hz, with the peak
  activation as confidence. Frames below 0.5 confidence are unvoiced.

### Test WAVs and observed results (Dec 7, 2026)

The test WAVs are synthetic hums made by `generate-test-wavs.py`
(sine + 2nd/3rd harmonics, ±0.4% vibrato at 5.5 Hz, 40 ms attack /
60 ms release, 40 ms articulation gaps between notes):

| file | notes | result |
|---|---|---|
| `test-data/twinkle-hum.wav` (7.56 s, C major) | 14, exactly C C G G A A G F F E E D D C | Twinkle **#1 at 0.23** (next: Ode to Joy 1.59) |
| `test-data/twinkle-hum-transposed.wav` (9.83 s, +4 semitones, 1.3× slower) | 14, exactly E E B B C# C# B A A G# G# F# F# E | Twinkle **#1 at 0.23** (next: Ode to Joy 1.60) |
| `test-data/twinkle-hum-44100-stereo.wav` (same tune, 44.1 kHz stereo) | identical to the 16 kHz mono run | Twinkle **#1 at 0.23** — downmix + resample path verified |

- **Voicing:** 95% of frames voiced on the clean synthetic hums
  (720/757 and 936/983).
- **Speed:** ~0.2× real-time on this VM's shared CPU — 1.5 s to track
  7.6 s of audio, 1.9 s for 9.8 s (first run in a fresh process was
  slower, ~0.33×). A 15 s hum should track in ~3 s.
- **Pitch accuracy:** frame frequencies sit within ~±10 cents of the
  target (the argmax decode quantises to 20-cent bins), which the
  segmenter's rounding to the nearest MIDI note absorbs completely.
- **Limitations seen so far:** none on clean synthetic audio, but these
  are the things to watch on a real hum — (1) frames straddling a
  note onset or a fade-out can briefly report a wrong pitch with
  confidence just over 0.5, producing a short spurious note (the
  segmenter's 80 ms minimum and median filter mostly eat these);
  (2) confidence on pure tones is ~0.8–0.9 rather than ~1.0, so the
  0.5 threshold has less headroom than on speech — if a quiet real
  hum drops frames mid-note, lower the threshold or check the
  `--frames` dump; (3) decoding is plain argmax, not torchcrepe's
  ±4-bin weighted mean, so pitch is quantised to 20 cents (fine for
  note segmentation, not for a tuner display).

## The MIDI library (`midi-library/`)

10 public-domain songs, downloaded Dec 8, 2026 from the Piano MIDI
Collection at https://zz85.github.io/midiviz/midis/ (direct `.mid`
links, all verified `MThd` on download). That collection credits
**piano-midi.de by Bernd Krüger (CC BY-SA 3.0)** for the classical
pieces and the **Mutopia Project (CC BY-SA 3.0/4.0 or public domain)**
for the Bach Well-Tempered Clavier / Goldberg files; every composer
here died over a century ago, so the music itself is public domain.
Personal/learning use.

| file | piece | melody track picked (heuristic) | melody notes |
|---|---|---|---|
| `elise.mid` | Beethoven — Für Elise | 1 "Piano right" (highest avg pitch 72.4) | 550 |
| `bach_846.mid` | Bach — Prelude & Fugue in C, BWV 846 | 3 "Fuga 1" (highest avg pitch 73.9) | 219 |
| `bach_goldberg_aria.mid` | Bach — Goldberg Variations, Aria | 1 "Right hand" (highest avg pitch 72.9) | 332 |
| `mz_545_1.mid` | Mozart — Sonata K.545, 1st mvt | 1 "Piano right" (highest avg pitch 75.8) | 1330 |
| `mz_331_3.mid` | Mozart — Rondo alla Turca, K.331 | 1 "Piano right" (highest avg pitch 77.0) | 1222 |
| `beethoven_sym5_1.mid` | Beethoven — Symphony No. 5, 1st mvt | 1 "2 Flutes" (highest avg pitch 84.2) | 541 |
| `grieg_morning.mid` | Grieg — Morning Mood (Peer Gynt) | 1 "Flute 1" (highest avg pitch 82.1) | 278 |
| `dvorak_newworld_2.mid` | Dvořák — New World Symphony, 2nd mvt | 1 "Flutes 1&2" (highest avg pitch 84.0) | 287 |
| `handel_hornpipe.mid` | Handel — Water Music, Hornpipe | 8 "Violin I" (tied on avg pitch 77.8 → most notes in vocal range) | 591 |
| `deb_clai.mid` | Debussy — Clair de Lune | 1 "Piano right" (highest avg pitch 73.8) | 419 |

Melody-track notes (sketch §4, in order: name → highest average
pitch → most notes in vocal range 55–84):

- No file has a track named like melody/vocal/lead, so step 1 never
  fires on this set; step 2 decides 9 of 10, step 3 breaks the tie on
  `handel_hornpipe.mid`.
- **Known heuristic miss:** `bach_846.mid` contains the Prelude *and*
  the Fugue; the pick landed on "Fuga 1" (a fugue voice) instead of
  the Prelude's "Piano right". The prelude's arpeggiated right hand
  averages lower than the fugue voices. Acceptable for v1 — the pick
  is logged per file, and a hum of the fugue subject would still match.
- Orchestral files pick the highest woodwind/string line (flutes in
  Sym 5 and the New World Largo), which doubles the famous theme in
  unison with the strings — the opening contour is the same either way.
- Chords are collapsed to their highest pitch (the melody usually sits
  on top); see `MidiLibrary.Monophonic`. Durations come from the
  file's own tempo map (set-tempo events; 120 bpm default).

### MIDI verification (Dec 8, 2026)

`midi <file>` was run on all 10 files: every one parses (format 1),
every picked track is a sensible melodic line, and the Für Elise
extraction reads exactly as the opening should —
`E5 D#5 E5 D#5 E5 B4 D5 C5 A4 C4 E4 A4 B4 E4 …` at ~215 ms eighths /
~434 ms quarters.

End-to-end hum test (synthetic hums from `generate-midi-hum-wavs.py`,
which reads the CLI's own `midi` output so the hum is built from
exactly what the parser extracted — first 14 melody notes, +4
semitones, 1.3× slower, same voice model as the Twinkle hums):

| file | notes segmented | result |
|---|---|---|
| `test-data/elise-hum.wav` (5.24 s) | 14, exactly G#5 G5 G#5 G5 G#5 D#5 F#5 E5 C#5 E4 G#4 C#5 D#5 G#4 | **elise #1 at 0.04** (next: handel_hornpipe 3.29) |
| `test-data/mozart-hum.wav` (7.81 s) | 14, exactly the transposed K.545 opening | **mz_545_1 #1 at 0.13** (next: handel_hornpipe 3.61; elise not in top 5) |

Control check: the same elise hum ranked against the built-in tunes
only (no `--midi`) tops out at 4.02 (Happy Birthday) — the MIDI
library is what makes the match, and the margin (#1 vs #2) is ~80×
on the Für Elise test. CREPE tracking on these hums: 88–92% voiced,
~0.23× real-time.

## NuGet note (this VM only)

`dotnet`'s NuGet client cannot reach `api.nuget.org` from this VM
(the egress proxy works for curl but not for NuGet's HTTP stack), so
the packages were fetched with curl into `../local-feed/` and the
solution's `nuget.config` points at that folder as a local source
(nuget.org stays listed for machines with normal access). The feed
holds `Microsoft.ML.OnnxRuntime` 1.23.2 plus its transitive deps
(`Microsoft.ML.OnnxRuntime.Managed` 1.23.2, `System.Memory` 4.5.5,
`System.Numerics.Tensors` 9.0.0). `Directory.Build.props` disables the
NuGet vulnerability audit, which would otherwise warn (NU1900) on
every build because it can't reach nuget.org. On a normal machine
none of this matters — `dotnet restore` just works.

## Next steps (from the sketch)

1. ~~Build the MIDI library~~ — done Dec 8, 2026 (dependency-free SMF
   parser, melody-track heuristic, 10-song library, end-to-end hum
   test passing). Still open: swap the in-memory library for a SQLite
   store so a larger catalogue (e.g. Lakh MIDI) doesn't need re-parsing
   on every run.
2. Add n-gram pre-filtering once the library passes ~10k songs.
3. Mic capture (NAudio `WaveInEvent`) replacing the wav file input.
