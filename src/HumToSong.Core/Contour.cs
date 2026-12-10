namespace HumToSong.Core;

/// <summary>
/// One step of a melody contour: how far the pitch moved from the previous
/// note (semitones) and how its duration compares (ratio). Matching on deltas
/// and ratios — not absolute notes or milliseconds — is what makes a hum
/// match when sung off-key and at the wrong speed.
/// </summary>
public readonly record struct ContourStep(int SemitoneDelta, double DurationRatio);

public static class Contour
{
    /// <summary>Notes (from segmentation or MIDI) -> contour steps.</summary>
    public static IReadOnlyList<ContourStep> FromNotes(IReadOnlyList<Note> notes)
    {
        var steps = new List<ContourStep>(notes.Count);
        for (int i = 0; i < notes.Count; i++)
        {
            int delta = i == 0 ? 0 : notes[i].MidiNote - notes[i - 1].MidiNote;
            double ratio = i == 0 ? 1.0
                : Math.Clamp((double)notes[i].DurationMs / notes[i - 1].DurationMs, 0.25, 4.0);
            steps.Add(new ContourStep(delta, ratio));
        }
        return steps;
    }

    /// <summary>
    /// Convenience: (MIDI note, beats) pairs -> contour, taking a tempo in
    /// beats-per-minute so durations land in milliseconds.
    /// </summary>
    public static IReadOnlyList<ContourStep> FromMidiBeats(
        IReadOnlyList<(int Midi, double Beats)> notes, double bpm = 120)
    {
        double msPerBeat = 60_000.0 / bpm;
        var ns = notes.Select(n => new Note(n.Midi, 0, (int)(n.Beats * msPerBeat))).ToList();
        // Rebuild with real start times so durations stay exact.
        var timed = new List<Note>();
        int t = 0;
        foreach (var n in ns) { timed.Add(n with { StartMs = t }); t += n.DurationMs; }
        return FromNotes(timed);
    }
}
