namespace HumToSong.Core;

/// <summary>A single sung note: MIDI note number, start and duration in ms.</summary>
public readonly record struct Note(int MidiNote, int StartMs, int DurationMs);

/// <summary>
/// Groups a pitch track into discrete notes. A note boundary fires when the
/// smoothed pitch moves more than a semitone and stays there for at least
/// <see cref="MinNoteMs"/> — that "stays there" rule is what kills
/// vibrato and scoop false-notes.
/// </summary>
public static class NoteSegmenter
{
    public const float ConfidenceThreshold = 0.5f;
    public const int MinNoteMs = 80;

    public static IReadOnlyList<Note> Segment(IReadOnlyList<PitchFrame> frames)
    {
        if (frames.Count == 0) return Array.Empty<Note>();

        // 1. Hz -> MIDI note number, dropping unvoiced/low-confidence frames.
        var midi = new List<(int TimeMs, int Midi)>();
        foreach (var f in frames)
        {
            if (f.FrequencyHz <= 0 || f.Confidence < ConfidenceThreshold) continue;
            int note = (int)Math.Round(69 + 12 * Math.Log2(f.FrequencyHz / 440.0));
            midi.Add((f.TimeMs, note));
        }
        if (midi.Count == 0) return Array.Empty<Note>();

        // 2. Rolling median over ~50 ms to smooth vibrato.
        var smoothed = MedianFilter(midi, windowMs: 50);

        // 3. Walk the smoothed curve; a run of the same pitch >= MinNoteMs is a note.
        // A boundary fires on a pitch change OR on a time gap (dropped frames):
        // repeated notes of the same pitch are articulated with a tiny break,
        // and without the gap rule "C C" would collapse into one long C.
        // Frame hop is 10 ms, so any jump > 20 ms means frames were dropped.
        int runStart = 0;
        var runs = new List<(Note Note, bool StartsAfterGap)>();
        for (int i = 1; i <= smoothed.Count; i++)
        {
            bool pitchChange = i == smoothed.Count || smoothed[i].Midi != smoothed[runStart].Midi;
            bool timeGap = i < smoothed.Count && i > 0
                && smoothed[i].TimeMs - smoothed[i - 1].TimeMs > 20;
            bool boundary = pitchChange || timeGap;
            if (!boundary) continue;

            int start = smoothed[runStart].TimeMs;
            int end = i < smoothed.Count ? smoothed[i].TimeMs : smoothed[^1].TimeMs + 10;
            if (end - start >= MinNoteMs)
                runs.Add((new Note(smoothed[runStart].Midi, start, end - start),
                    runStart > 0 && smoothed[runStart].TimeMs - smoothed[runStart - 1].TimeMs > 20));
            runStart = i;
        }

        // 4. Merge adjacent same-pitch notes ONLY when they touch with no gap
        // between them — that is a median-filter fragment of one long note.
        // Notes separated by an articulation gap stay separate.
        var merged = new List<Note>();
        foreach (var (note, startsAfterGap) in runs)
        {
            if (!startsAfterGap && merged.Count > 0 && merged[^1].MidiNote == note.MidiNote)
            {
                var last = merged[^1];
                merged[^1] = last with { DurationMs = last.DurationMs + note.DurationMs };
            }
            else merged.Add(note);
        }
        return merged;
    }

    private static List<(int TimeMs, int Midi)> MedianFilter(
        List<(int TimeMs, int Midi)> input, int windowMs)
    {
        var output = new List<(int, int)>(input.Count);
        for (int i = 0; i < input.Count; i++)
        {
            int t = input[i].TimeMs;
            var window = input
                .Where(p => Math.Abs(p.TimeMs - t) <= windowMs / 2)
                .Select(p => p.Midi)
                .OrderBy(n => n)
                .ToList();
            output.Add((t, window[window.Count / 2]));
        }
        return output;
    }
}
