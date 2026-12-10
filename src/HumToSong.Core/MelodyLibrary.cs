namespace HumToSong.Core;

public sealed record Melody(string Title, string Artist, IReadOnlyList<ContourStep> Contour);

/// <summary>
/// A tiny built-in library so the matcher can be tested end to end before
/// the MIDI/Lakh library builder exists. Melodies are (MIDI note, beats);
/// durations are uniform unless a tune needs a held note.
/// </summary>
public static class MelodyLibrary
{
    private static Melody FromBeats(string title, string artist,
        IReadOnlyList<(int Midi, double Beats)> notes, double bpm = 120) =>
        new(title, artist, Contour.FromMidiBeats(notes, bpm));

    public static IReadOnlyList<Melody> BuiltIn { get; } = new[]
    {
        FromBeats("Twinkle Twinkle Little Star", "Traditional",
            new (int, double)[]
            {
                (60,1),(60,1),(67,1),(67,1),(69,1),(69,1),(67,2),
                (65,1),(65,1),(64,1),(64,1),(62,1),(62,1),(60,2),
            }),
        FromBeats("Ode to Joy", "Beethoven",
            new (int, double)[]
            {
                (64,1),(64,1),(65,1),(67,1),(67,1),(65,1),(64,1),(62,1),
                (60,1),(60,1),(62,1),(64,1),(64,1.5),(62,0.5),(62,2),
            }),
        FromBeats("Happy Birthday", "Traditional",
            new (int, double)[]
            {
                (55,0.75),(55,0.25),(57,1),(55,1),(60,1),(59,2),
                (55,0.75),(55,0.25),(57,1),(55,1),(62,1),(60,2),
            }),
        FromBeats("Jingle Bells", "Traditional",
            new (int, double)[]
            {
                (64,1),(64,1),(64,2),(64,1),(64,1),(64,2),
                (64,1),(67,1),(60,1.5),(62,0.5),(64,2),
            }),
        FromBeats("Mary Had a Little Lamb", "Traditional",
            new (int, double)[]
            {
                (64,1),(62,1),(60,1),(62,1),(64,1),(64,1),(64,2),
                (62,1),(62,1),(62,2),(64,1),(67,1),(67,2),
            }),
        FromBeats("Row, Row, Row Your Boat", "Traditional",
            new (int, double)[]
            {
                (60,1),(60,1),(60,1),(62,1),(64,1),
                (64,1),(62,1),(64,1),(65,1),(67,1),
            }),
    };
}
