namespace HumToSong.Core;

/// <summary>
/// One MIDI file loaded into the matcher: the <see cref="Melody"/> plus
/// the audit trail for which track was picked and why.
/// </summary>
public sealed record ExtractedMelody(
    Melody Melody,
    string FileName,
    int TrackIndex,
    string TrackName,
    string PickReason,
    int NoteCount,
    int LowestMidi,
    int HighestMidi,
    IReadOnlyList<Note> Notes);

/// <summary>
/// Builds melodies from Standard MIDI Files. MIDI notes are already
/// discrete, so they go straight to <see cref="Contour.FromNotes"/> —
/// no segmentation step (sketch §4).
/// </summary>
public static class MidiLibrary
{
    /// <summary>Vocal range used by the melody-track heuristic (sketch §4).</summary>
    public const int VocalRangeLow = 55; // G3

    /// <summary>Vocal range used by the melody-track heuristic (sketch §4).</summary>
    public const int VocalRangeHigh = 84; // C6

    /// <summary>
    /// Extracts the melody from one MIDI file. Title comes from the
    /// filename (no artist metadata is invented — <see cref="Melody.Artist"/>
    /// is empty for MIDI songs).
    /// </summary>
    public static ExtractedMelody ExtractMelody(string path)
    {
        var file = MidiFileParser.Parse(path);
        var (track, reason) = PickMelodyTrack(file);
        var notes = Monophonic(track.Notes);
        var melody = new Melody(
            Path.GetFileNameWithoutExtension(path),
            Artist: string.Empty,
            Contour.FromNotes(notes));
        return new ExtractedMelody(
            melody,
            Path.GetFileName(path),
            track.Index,
            track.Name ?? "(unnamed)",
            reason,
            notes.Count,
            notes.Min(n => n.MidiNote),
            notes.Max(n => n.MidiNote),
            notes);
    }

    /// <summary>
    /// Loads every <c>.mid</c> / <c>.midi</c> file in a folder (sorted by
    /// filename). Files that fail to parse are skipped; each skip and each
    /// track pick is reported through <paramref name="log"/> when given.
    /// </summary>
    public static IReadOnlyList<ExtractedMelody> LoadFolder(
        string folder, Action<string>? log = null)
    {
        var files = Directory
            .EnumerateFiles(folder)
            .Where(f => f.EndsWith(".mid", StringComparison.OrdinalIgnoreCase)
                || f.EndsWith(".midi", StringComparison.OrdinalIgnoreCase))
            .OrderBy(f => f, StringComparer.OrdinalIgnoreCase)
            .ToList();

        var result = new List<ExtractedMelody>();
        foreach (string file in files)
        {
            try
            {
                var extracted = ExtractMelody(file);
                log?.Invoke($"{extracted.FileName}: picked track {extracted.TrackIndex} " +
                    $"\"{extracted.TrackName}\" ({extracted.PickReason}), " +
                    $"{extracted.NoteCount} melody notes, " +
                    $"range {extracted.LowestMidi}–{extracted.HighestMidi}");
                result.Add(extracted);
            }
            catch (Exception ex) when (ex is InvalidDataException or IOException)
            {
                log?.Invoke($"{Path.GetFileName(file)}: SKIPPED — {ex.Message}");
            }
        }
        return result;
    }

    /// <summary>
    /// The melody-track heuristic, in the sketch's order (§4):
    /// 1. a track named like melody/vocal/lead;
    /// 2. the track with the highest average pitch;
    /// 3. among tracks tied on average pitch, the one with the most
    /// notes in the vocal range (MIDI 55–84).
    /// This heuristic is wrong sometimes — that is expected for v1, which
    /// is why the pick and its reason are logged per file.
    /// </summary>
    public static (MidiTrack Track, string Reason) PickMelodyTrack(ParsedMidiFile file)
    {
        var withNotes = file.Tracks.Where(t => t.Notes.Count > 0).ToList();
        if (withNotes.Count == 0)
            throw new InvalidDataException("no track contains any notes.");

        var named = withNotes.FirstOrDefault(t =>
            t.Name is not null && (t.Name.Contains("melod", StringComparison.OrdinalIgnoreCase)
                || t.Name.Contains("vocal", StringComparison.OrdinalIgnoreCase)
                || t.Name.Contains("lead", StringComparison.OrdinalIgnoreCase)));
        if (named is not null)
            return (named, "track name matches melody/vocal/lead");

        double bestAverage = withNotes.Max(t => t.Notes.Average(n => n.MidiNote));
        // Tracks within half a semitone of the best average count as tied.
        var tied = withNotes
            .Where(t => Math.Abs(t.Notes.Average(n => n.MidiNote) - bestAverage) < 0.5)
            .ToList();
        if (tied.Count == 1)
            return (tied[0], $"highest average pitch ({bestAverage:F1})");

        var mostInRange = tied
            .OrderByDescending(t => t.Notes.Count(n =>
                n.MidiNote is >= VocalRangeLow and <= VocalRangeHigh))
            .First();
        return (mostInRange,
            $"most notes in vocal range {VocalRangeLow}–{VocalRangeHigh} " +
            $"(tied on average pitch {bestAverage:F1})");
    }

    /// <summary>
    /// Collapses a track to a single melodic line: notes starting at the
    /// same millisecond (a chord) keep only the highest pitch — the melody
    /// usually sits on top of the harmony. Without this, the contour would
    /// jump up and down inside every chord.
    /// </summary>
    private static IReadOnlyList<Note> Monophonic(IReadOnlyList<Note> notes) =>
        notes
            .GroupBy(n => n.StartMs)
            .Select(g => g.OrderByDescending(n => n.MidiNote).First())
            .OrderBy(n => n.StartMs)
            .ToList();
}
