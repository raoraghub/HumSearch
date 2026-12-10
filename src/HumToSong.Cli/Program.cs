using System.Diagnostics;
using HumToSong.Core;

// Usage:
//   dotnet run                          -> built-in demo (see below)
//   dotnet run -- notes "C5:1 C5:1 G5:1 G5:1 A5:1 A5:1 G5:2"
//                                       -> match a melody you type in
//   dotnet run -- hum test-data/twinkle-hum.wav [--model <path-to-crepe.onnx>]
//                                       -> track a real hum and rank it
//   dotnet run -- hum test-data/twinkle-hum.wav --midi midi-library/
//                                       -> rank against the built-in tunes
//                                          PLUS every .mid in the folder
//   dotnet run -- midi midi-library/elise.mid
//                                       -> show the melody extracted from
//                                          one MIDI file (notes + contour)
// Notes are NAME:BEATS, e.g. C#4:0.5, Bb3:2. Sharps use '#', flats 'b'.
// The CREPE model is found via --model, the CREPE_MODEL_PATH env var, or
// by searching upwards from the working directory / app directory for
// models/crepe-tiny.onnx (see ResolveModelPath).

if (args.Length >= 2 && args[0] == "notes")
{
    var notes = ParseNotes(args[1]);
    var contour = Contour.FromMidiBeats(notes);
    PrintRanking(contour, "your melody");
    return 0;
}

if (args.Length >= 2 && args[0] == "hum")
{
    return RunHum(args[1], ParseFlagArg(args, "--model"), ParseFlagArg(args, "--midi"),
        args.Contains("--frames"));
}

if (args.Length >= 2 && args[0] == "midi")
{
    return RunMidi(args[1]);
}

RunDemo();
return 0;

static string? ParseFlagArg(string[] args, string flag)
{
    for (int i = 0; i + 1 < args.Length; i++)
        if (args[i] == flag)
            return args[i + 1];
    return null;
}

static int RunMidi(string midiPath)
{
    if (!File.Exists(midiPath))
    {
        Console.WriteLine($"No such file: {midiPath}");
        return 1;
    }

    ParsedMidiFile file;
    try
    {
        file = MidiFileParser.Parse(midiPath);
    }
    catch (InvalidDataException ex)
    {
        Console.WriteLine($"Could not parse {midiPath}: {ex.Message}");
        return 1;
    }

    Console.WriteLine($"=== MIDI: {midiPath} ===\n");
    Console.WriteLine($"Format {file.Format}, {file.TicksPerQuarterNote} ticks per quarter note, " +
        $"{file.Tracks.Count} tracks.");
    foreach (var track in file.Tracks)
        Console.WriteLine($"  track {track.Index,2}: {(track.Name ?? "(unnamed)"),-55} " +
            $"{track.Notes.Count,5} notes" +
            (track.Channels.Count > 0 ? $"  ch {string.Join(",", track.Channels)}" : ""));
    Console.WriteLine();

    var extracted = MidiLibrary.ExtractMelody(midiPath);
    Console.WriteLine($"Melody track: {extracted.TrackIndex} \"{extracted.TrackName}\" " +
        $"({extracted.PickReason}).");
    Console.WriteLine($"Melody: {extracted.NoteCount} notes, " +
        $"range {MidiToName(extracted.LowestMidi)}–{MidiToName(extracted.HighestMidi)} " +
        $"(MIDI {extracted.LowestMidi}–{extracted.HighestMidi}).\n");

    // The raw melody notes, in the same NAME(ms) form as the hum command
    // prints — pipe this into a hum generator to build a test WAV from it.
    Console.WriteLine("Melody notes (NAME(duration ms)):");
    PrintWrapped(extracted.Notes.Select(n => $"{MidiToName(n.MidiNote)}({n.DurationMs}ms)"));
    Console.WriteLine();

    var contour = extracted.Melody.Contour;
    Console.WriteLine($"Contour ({contour.Count} steps) — semitone deltas:");
    PrintWrapped(contour.Select(s => s.SemitoneDelta.ToString("+0;-0;0")));
    Console.WriteLine("Duration ratios:");
    PrintWrapped(contour.Select(s => s.DurationRatio.ToString("0.##")));
    Console.WriteLine();
    return 0;
}

static void PrintWrapped(IEnumerable<string> items, int width = 100)
{
    string line = "  ";
    foreach (string item in items)
    {
        if (line.Length + item.Length + 1 > width)
        {
            Console.WriteLine(line);
            line = "  ";
        }
        line += item + " ";
    }
    if (line.Trim().Length > 0) Console.WriteLine(line);
}

static int RunHum(string wavPath, string? explicitModelPath, string? midiFolder, bool printFrames)
{
    if (!File.Exists(wavPath))
    {
        Console.WriteLine($"No such file: {wavPath}");
        return 1;
    }

    // The ranking library: the 6 built-in tunes, plus every .mid in
    // --midi <folder> when given.
    var library = MelodyLibrary.BuiltIn.ToList();
    if (midiFolder is not null)
    {
        if (!Directory.Exists(midiFolder))
        {
            Console.WriteLine($"No such folder: {midiFolder}");
            return 1;
        }
        Console.WriteLine($"=== MIDI library: {midiFolder} ===");
        var midiSongs = MidiLibrary.LoadFolder(midiFolder, Console.WriteLine);
        library.AddRange(midiSongs.Select(m => m.Melody));
        Console.WriteLine($"Loaded {midiSongs.Count} MIDI songs " +
            $"(+ {MelodyLibrary.BuiltIn.Count} built-in tunes).\n");
        if (midiSongs.Count == 0)
        {
            Console.WriteLine("No usable MIDI files found in that folder.");
            return 1;
        }
    }

    string modelPath;
    try
    {
        modelPath = ResolveModelPath(explicitModelPath);
    }
    catch (FileNotFoundException ex)
    {
        Console.WriteLine(ex.Message);
        return 1;
    }

    Console.WriteLine($"=== Hum-to-Song: {wavPath} ===\n");

    var wav = WavLoader.Load(wavPath);
    Console.WriteLine($"Audio: {wav.DurationSeconds:F2}s, " +
        $"source {wav.SourceSampleRate} Hz, {wav.SourceChannels} channel(s) " +
        $"-> {wav.Samples16k.Length} samples at 16 kHz mono.");

    using var tracker = new CrepePitchTracker(modelPath);
    var sw = Stopwatch.StartNew();
    var frames = tracker.Track(wav.Samples16k);
    sw.Stop();
    double rtf = sw.Elapsed.TotalSeconds / wav.DurationSeconds;
    int voiced = frames.Count(f => f.FrequencyHz > 0);
    Console.WriteLine($"Pitch track: {frames.Count} frames ({frames.Count / 100.0:F1}s), " +
        $"{voiced} voiced ({100.0 * voiced / frames.Count:F0}%), " +
        $"tracked in {sw.Elapsed.TotalSeconds:F2}s ({rtf:F2}x real-time).\n");

    var notes = NoteSegmenter.Segment(frames);
    if (printFrames)
    {
        Console.WriteLine("Raw pitch track (time ms, Hz, confidence):");
        foreach (var f in frames)
            Console.WriteLine($"  {f.TimeMs,5}  {(f.FrequencyHz > 0 ? f.FrequencyHz.ToString("F1") : "-"),7}  {f.Confidence:F2}");
        Console.WriteLine();
    }
    Console.WriteLine("Segmented notes: " +
        (notes.Count == 0
            ? "(none — try a louder/cleaner hum, or lower the confidence threshold)"
            : string.Join(" ", notes.Select(n =>
                $"{MidiToName(n.MidiNote)}({n.DurationMs}ms)"))));
    Console.WriteLine($"  ({notes.Count} notes)\n");

    if (notes.Count < 2)
    {
        Console.WriteLine("Too few notes to match — nothing to rank.");
        return 1;
    }

    var queryContour = Contour.FromNotes(notes);
    PrintRanking(queryContour, $"your hum ({notes.Count} notes)", library);
    return 0;
}

/// <summary>
/// Finds the CREPE model: explicit --model path first, then the
/// CREPE_MODEL_PATH env var, then a search upwards from the working
/// directory and from the app directory for models/crepe-tiny.onnx.
/// (The model lives in the workspace at hum-to-song/models/; the app
/// binary sits several levels below it, hence the walk upwards.)
/// </summary>
static string ResolveModelPath(string? explicitPath)
{
    if (explicitPath is not null && File.Exists(explicitPath))
        return Path.GetFullPath(explicitPath);

    string? env = Environment.GetEnvironmentVariable("CREPE_MODEL_PATH");
    if (env is not null && File.Exists(env))
        return env;

    foreach (string start in new[] { Directory.GetCurrentDirectory(), AppContext.BaseDirectory })
    {
        var dir = new DirectoryInfo(start);
        while (dir is not null)
        {
            string candidate = Path.Combine(dir.FullName, "models", "crepe-tiny.onnx");
            if (File.Exists(candidate))
                return candidate;
            dir = dir.Parent;
        }
    }

    throw new FileNotFoundException(
        "CREPE model not found. Download onnx/tiny.onnx from " +
        "https://huggingface.co/FredrikKarlssonSpeech/torchcrepe-onnx " +
        "into <workspace>/hum-to-song/models/crepe-tiny.onnx, or pass " +
        "--model <path> / set CREPE_MODEL_PATH.");
}

static void RunDemo()
{
    Console.WriteLine("=== Hum-to-Song starter: smoke tests ===\n");

    // TEST 1 — segmentation: synthetic pitch frames for Twinkle Twinkle
    // (each note 500 ms, 10 ms hop, clean confidence), run through the
    // real segmenter and check the notes come back as expected.
    var frames = new List<PitchFrame>();
    int[] twinkle = { 60, 60, 67, 67, 69, 69, 67, 65, 65, 64, 64, 62, 62, 60 };
    int t = 0;
    foreach (int midi in twinkle)
    {
        double hz = 440 * Math.Pow(2, (midi - 69) / 12.0);
        for (int ms = 0; ms < 500; ms += 10)
            frames.Add(new PitchFrame(t + ms, (float)hz, 0.9f));
        // A short unvoiced gap between notes, as a real hum articulates them.
        for (int ms = 0; ms < 40; ms += 10)
            frames.Add(new PitchFrame(t + 500 + ms, 0f, 0f));
        t += 540;
    }
    var notes = NoteSegmenter.Segment(frames);
    Console.WriteLine("Segmented notes: " +
        string.Join(" ", notes.Select(n => $"{n.MidiNote}({n.DurationMs}ms)")));
    bool segOk = notes.Select(n => n.MidiNote).SequenceEqual(twinkle);
    Console.WriteLine(segOk
        ? "Segmentation: PASS — notes match the hummed tune.\n"
        : "Segmentation: FAIL — check NoteSegmenter knobs (MinNoteMs / smoothing).\n");

    // TEST 2 — the make-or-break test: hum Twinkle transposed UP 4 semitones
    // and 1.3x slower, with slightly uneven timing. If the contour idea works,
    // it still ranks #1 despite the key and tempo being wrong.
    var hum = new List<(int Midi, double Beats)>();
    foreach (int midi in twinkle)
        hum.Add((midi + 4, 1.3)); // same shape, wrong key, wrong speed
    var contour = Contour.FromMidiBeats(hum);
    PrintRanking(contour, "Twinkle hummed +4 semitones, 1.3x slower");

    var top = DtwMatcher.Rank(contour, MelodyLibrary.BuiltIn, 1)[0];
    Console.WriteLine(top.Song.Title.StartsWith("Twinkle")
        ? "\nMatcher: PASS — the off-key, off-tempo hum still wins."
        : "\nMatcher: FAIL — expected Twinkle Twinkle at #1.");
}

static void PrintRanking(IReadOnlyList<ContourStep> contour, string label,
    IReadOnlyList<Melody>? library = null)
{
    library ??= MelodyLibrary.BuiltIn;
    Console.WriteLine($"Top 5 matches for {label}:");
    foreach (var (song, score) in DtwMatcher.Rank(contour, library, 5))
        Console.WriteLine($"  {score,6:F2}  {song.Title}" +
            (string.IsNullOrEmpty(song.Artist) ? "" : $" — {song.Artist}"));
    Console.WriteLine();
}

static string MidiToName(int midi)
{
    string[] names = { "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B" };
    return $"{names[midi % 12]}{midi / 12 - 1}";
}

static IReadOnlyList<(int Midi, double Beats)> ParseNotes(string input)
{
    var offsets = new Dictionary<char, int>
        { ['C'] = 0, ['D'] = 2, ['E'] = 4, ['F'] = 5, ['G'] = 7, ['A'] = 9, ['B'] = 11 };
    var result = new List<(int, double)>();
    foreach (var token in input.Split(' ', StringSplitOptions.RemoveEmptyEntries))
    {
        var parts = token.Split(':');
        string name = parts[0];
        double beats = parts.Length > 1 ? double.Parse(parts[1]) : 1.0;
        int semi = offsets[char.ToUpperInvariant(name[0])];
        int i = 1;
        if (i < name.Length && (name[i] == '#' || name[i] == 'b'))
        {
            semi += name[i] == '#' ? 1 : -1;
            i++;
        }
        int octave = int.Parse(name[i..]);
        result.Add((12 * (octave + 1) + semi, beats));
    }
    return result;
}
