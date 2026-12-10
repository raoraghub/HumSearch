using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace HumToSong.Core;

/// <summary>
/// CREPE (tiny) pitch tracker running on ONNX Runtime.
///
/// Model: CREPE tiny, an ONNX re-export of the upstream torchcrepe
/// checkpoint (same weights, same architecture, only the serialization
/// format changes). Source:
/// https://huggingface.co/FredrikKarlssonSpeech/torchcrepe-onnx
/// (file <c>onnx/tiny.onnx</c>, fp32, 1.96 MB, MIT — weights from
/// marl/crepe, PyTorch port by maxrmorrison/torchcrepe).
///
/// How it works, per the model card and torchcrepe's reference pipeline:
/// <list type="bullet">
///   <item>Audio is framed into 1024-sample (64 ms) windows at 16 kHz with
///   a 160-sample (10 ms) hop. The audio is zero-padded by 512 samples on
///   each side first, so frame <c>i</c> is centred at <c>i * 10 ms</c>.</item>
///   <item>Each frame is normalised to zero mean / unit variance before it
///   goes in (torchcrepe's <c>preprocess</c> step). Normalisation is
///   idempotent, so doing it here is safe even if an export ever folds it
///   into the graph.</item>
///   <item>The model outputs a 360-bin salience curve per frame (bins are
///   20 cents apart, bin 0 ≈ 31.7 Hz, bin 359 ≈ 2012 Hz — roughly C1–B7).
///   Pitch is the argmax bin, converted cents → Hz; the activation at that
///   bin is the voicing confidence.</item>
/// </list>
///
/// Knobs that matter:
/// <list type="bullet">
///   <item><see cref="ConfidenceThreshold"/> (0.5): frames below this are
///   reported unvoiced (0 Hz). The upstream torchcrepe default is 0.21 and
///   a PTDB-TUG benchmark of this export found 0.58 best for speech; 0.5
///   is the middle ground the sketch suggests, and clean hums sit well
///   above it (typically 0.8–0.99).</item>
///   <item>Decoding is plain argmax, not the ±4-bin weighted mean torchcrepe
///   uses for sub-bin accuracy. Argmax quantises to 20 cents (≤ 10 cents
///   error = 0.1 semitone), which is fine for note segmentation — the
///   weighted mean is a one-line upgrade if finer pitch is ever needed.</item>
/// </list>
/// </summary>
public sealed class CrepePitchTracker : IPitchTracker, IDisposable
{
    /// <summary>Sample rate the model expects (Hz).</summary>
    public const int SampleRate = 16000;

    /// <summary>CREPE frame length: 1024 samples = 64 ms at 16 kHz.</summary>
    public const int FrameSize = 1024;

    /// <summary>Hop between frames: 160 samples = 10 ms at 16 kHz.</summary>
    public const int HopSize = 160;

    /// <summary>Number of pitch bins the model outputs.</summary>
    public const int Bins = 360;

    /// <summary>
    /// Frames with confidence below this are reported unvoiced (0 Hz).
    /// NoteSegmenter applies the same 0.5 cut when it segments.
    /// </summary>
    public const float ConfidenceThreshold = 0.5f;

    // CREPE pads the signal by half a frame on each side so that frame i is
    // centred at i * 10 ms (see the original marl/crepe preprocessing).
    private const int PadSamples = FrameSize / 2;

    // Bin b is at cents = 20 * b + 1997.3794084376191, and
    // f0 = 10 * 2^(cents / 1200). (torchcrepe decode.py.)
    private const double CentsPerBin = 20.0;
    private const double CentsOffset = 1997.3794084376191;

    // Frames per Run() call — bounds the tensor size for long recordings.
    private const int MaxFramesPerRun = 1024;

    private readonly InferenceSession _session;
    private bool _disposed;

    /// <param name="modelPath">Path to a CREPE ONNX file (e.g. crepe-tiny.onnx).</param>
    public CrepePitchTracker(string modelPath)
    {
        if (!File.Exists(modelPath))
            throw new FileNotFoundException(
                $"CREPE model not found: {modelPath}. " +
                "Download onnx/tiny.onnx from " +
                "https://huggingface.co/FredrikKarlssonSpeech/torchcrepe-onnx " +
                "into <workspace>/hum-to-song/models/ (see the README).",
                modelPath);
        _session = new InferenceSession(modelPath);
    }

    public IReadOnlyList<PitchFrame> Track(ReadOnlyMemory<float> mono16kSamples)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        int sampleCount = mono16kSamples.Length;
        if (sampleCount == 0) return Array.Empty<PitchFrame>();

        // Frame count: with the 512-sample pad on each side, the last frame
        // starts at (frameCount - 1) * 160 <= sampleCount, so every frame
        // fits inside the padded signal.
        int frameCount = sampleCount / HopSize + 1;

        // Build all frames, per-frame normalised, into one flat buffer.
        var frames = new float[frameCount * FrameSize];
        var audio = mono16kSamples.Span;
        for (int i = 0; i < frameCount; i++)
        {
            int frameStart = i * HopSize - PadSamples; // in unpadded coords
            var dst = frames.AsSpan(i * FrameSize, FrameSize);

            double mean = 0;
            for (int j = 0; j < FrameSize; j++)
            {
                int src = frameStart + j;
                float s = src >= 0 && src < sampleCount ? audio[src] : 0f;
                dst[j] = s;
                mean += s;
            }
            mean /= FrameSize;

            double variance = 0;
            for (int j = 0; j < FrameSize; j++)
            {
                double d = dst[j] - mean;
                variance += d * d;
            }
            double std = Math.Sqrt(variance / FrameSize);

            // Zero-mean / unit-variance per frame. A (near-)silent frame has
            // std ~ 0; leave it as zeros rather than dividing by ~0 (which
            // would amplify numerical noise into a confident-looking frame).
            // The model then outputs low salience for it, as it should.
            if (std < 1e-8)
            {
                dst.Clear();
            }
            else
            {
                for (int j = 0; j < FrameSize; j++)
                    dst[j] = (float)((dst[j] - mean) / std);
            }
        }

        var result = new PitchFrame[frameCount];
        for (int batchStart = 0; batchStart < frameCount; batchStart += MaxFramesPerRun)
        {
            int batchCount = Math.Min(MaxFramesPerRun, frameCount - batchStart);
            var tensor = new DenseTensor<float>(
                new Memory<float>(frames, batchStart * FrameSize, batchCount * FrameSize),
                new[] { batchCount, FrameSize });

            using var outputs = _session.Run(
                new[] { NamedOnnxValue.CreateFromTensor("frames", tensor) });
            var probs = outputs
                .First(v => v.Name == "probabilities")
                .AsTensor<float>();

            for (int i = 0; i < batchCount; i++)
            {
                // Argmax over the 360 bins.
                int bestBin = 0;
                float bestActivation = float.MinValue;
                for (int b = 0; b < Bins; b++)
                {
                    float a = probs[i, b];
                    if (a > bestActivation)
                    {
                        bestActivation = a;
                        bestBin = b;
                    }
                }

                int timeMs = (batchStart + i) * 10; // 10 ms hop
                if (bestActivation < ConfidenceThreshold)
                {
                    // Unvoiced: keep the raw confidence (useful for
                    // diagnostics) but report no pitch.
                    result[batchStart + i] = new PitchFrame(timeMs, 0f, bestActivation);
                }
                else
                {
                    double cents = CentsPerBin * bestBin + CentsOffset;
                    double hz = 10.0 * Math.Pow(2.0, cents / 1200.0);
                    result[batchStart + i] = new PitchFrame(timeMs, (float)hz, bestActivation);
                }
            }
        }
        return result;
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _session.Dispose();
    }
}
