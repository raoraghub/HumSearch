namespace HumToSong.Core;

/// <summary>One pitch-tracker output frame (10 ms hop).</summary>
public readonly record struct PitchFrame(int TimeMs, float FrequencyHz, float Confidence);

/// <summary>
/// Turns mono 16 kHz audio into a pitch track. Implement with CREPE via
/// Microsoft.ML.OnnxRuntime (see the sketch). Not implemented yet on purpose:
/// the matcher below is fully testable without it.
/// </summary>
public interface IPitchTracker
{
    IReadOnlyList<PitchFrame> Track(ReadOnlyMemory<float> mono16kSamples);
}
