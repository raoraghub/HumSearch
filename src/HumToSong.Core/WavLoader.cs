namespace HumToSong.Core;

/// <summary>
/// A decoded WAV: mono float samples resampled to 16 kHz, plus the source
/// file's own format for diagnostics.
/// </summary>
public sealed record WavData(
    float[] Samples16k,
    int SourceSampleRate,
    int SourceChannels,
    double DurationSeconds);

/// <summary>
/// Dependency-free WAV reader: 16-bit PCM (the format the pitch tracker
/// needs) plus 8/24/32-bit PCM and IEEE float for robustness. No NAudio —
/// plain .NET keeps this working on Linux.
///
/// Behaviour: downmixes to mono (channel average) and resamples to 16 kHz
/// with simple linear interpolation. The resampler is deliberately naive:
/// it is fine for a 16 kHz target from common rates (44.1/48 kHz), but a
/// proper polyphase resampler would be better for production audio.
/// </summary>
public static class WavLoader
{
    /// <summary>Sample rate the pitch tracker expects (Hz).</summary>
    public const int TargetSampleRate = 16000;

    public static WavData Load(string path)
    {
        using var stream = File.OpenRead(path);
        return Load(stream);
    }

    public static WavData Load(Stream stream)
    {
        using var reader = new BinaryReader(stream, System.Text.Encoding.ASCII, leaveOpen: true);

        // RIFF header: "RIFF" <size> "WAVE"
        if (ReadFourCC(reader) != "RIFF")
            throw new InvalidDataException("Not a WAV file (missing RIFF header).");
        reader.ReadUInt32(); // total size — not needed
        if (ReadFourCC(reader) != "WAVE")
            throw new InvalidDataException("Not a WAV file (missing WAVE header).");

        int audioFormat = -1, channels = 0, sampleRate = 0, bitsPerSample = 0;
        byte[]? data = null;

        // Walk the chunks; skip anything we don't recognise (LIST, fact,
        // bext, ...). Chunk sizes are padded to even bytes.
        while (reader.BaseStream.Position + 8 <= reader.BaseStream.Length)
        {
            string chunkId = ReadFourCC(reader);
            uint chunkSize = reader.ReadUInt32();
            long chunkEnd = reader.BaseStream.Position + chunkSize;

            switch (chunkId)
            {
                case "fmt ":
                    audioFormat = reader.ReadUInt16();
                    channels = reader.ReadUInt16();
                    sampleRate = reader.ReadInt32();
                    reader.ReadInt32(); // byte rate
                    reader.ReadUInt16(); // block align
                    bitsPerSample = reader.ReadUInt16();
                    break;

                case "data":
                    data = reader.ReadBytes((int)chunkSize);
                    break;

                default:
                    break; // unknown chunk — skipped below
            }

            // Jump to the next chunk (chunk data is word-aligned).
            long next = chunkEnd + (chunkSize % 2);
            if (next > reader.BaseStream.Length) break;
            reader.BaseStream.Position = next;
        }

        if (audioFormat < 0 || data is null)
            throw new InvalidDataException("WAV file is missing its fmt or data chunk.");
        if (audioFormat != 1 && audioFormat != 3)
            throw new InvalidDataException(
                $"Unsupported WAV format {audioFormat}: only PCM (1) and IEEE float (3) are supported.");
        if (channels < 1)
            throw new InvalidDataException("WAV file has no channels.");
        if (sampleRate <= 0)
            throw new InvalidDataException("WAV file has an invalid sample rate.");

        float[] mono = DecodeToMono(data, audioFormat, bitsPerSample, channels);
        float[] resampled = sampleRate == TargetSampleRate
            ? mono
            : ResampleLinear(mono, sampleRate, TargetSampleRate);

        return new WavData(
            resampled,
            sampleRate,
            channels,
            (double)resampled.Length / TargetSampleRate);
    }

    private static string ReadFourCC(BinaryReader reader) =>
        new(reader.ReadChars(4));

    private static float[] DecodeToMono(byte[] data, int audioFormat, int bitsPerSample, int channels)
    {
        int bytesPerSample = bitsPerSample / 8;
        if (bytesPerSample == 0 || data.Length % (bytesPerSample * channels) != 0)
            throw new InvalidDataException(
                $"Unsupported WAV bit depth {bitsPerSample} (need 8, 16, 24 or 32).");

        int frameCount = data.Length / (bytesPerSample * channels);
        var mono = new float[frameCount];

        for (int i = 0; i < frameCount; i++)
        {
            double sum = 0;
            for (int c = 0; c < channels; c++)
            {
                int offset = (i * channels + c) * bytesPerSample;
                double sample = audioFormat switch
                {
                    // 8-bit PCM is unsigned, centred on 128.
                    1 when bitsPerSample == 8 => (data[offset] - 128) / 128.0,
                    1 when bitsPerSample == 16 => BitConverter.ToInt16(data, offset) / 32768.0,
                    1 when bitsPerSample == 24 => ReadInt24(data, offset) / 8388608.0,
                    1 when bitsPerSample == 32 => BitConverter.ToInt32(data, offset) / 2147483648.0,
                    3 when bitsPerSample == 32 => BitConverter.ToSingle(data, offset),
                    _ => throw new InvalidDataException(
                        $"Unsupported WAV combination: format {audioFormat}, {bitsPerSample}-bit."),
                };
                sum += sample;
            }
            // Downmix: average the channels.
            mono[i] = (float)(sum / channels);
        }
        return mono;
    }

    private static int ReadInt24(byte[] data, int offset) =>
        data[offset] | (data[offset + 1] << 8) | (data[offset + 2] << 16)
        | ((data[offset + 2] & 0x80) != 0 ? unchecked((int)0xFF000000) : 0);

    /// <summary>Naive linear-interpolation resampler (see class notes).</summary>
    private static float[] ResampleLinear(float[] input, int fromRate, int toRate)
    {
        if (input.Length == 0) return Array.Empty<float>();
        int outputLength = (int)Math.Round((double)input.Length * toRate / fromRate);
        var output = new float[outputLength];
        double step = (double)fromRate / toRate;
        for (int i = 0; i < outputLength; i++)
        {
            double pos = i * step;
            int j = (int)Math.Floor(pos);
            double frac = pos - j;
            float a = input[Math.Min(j, input.Length - 1)];
            float b = input[Math.Min(j + 1, input.Length - 1)];
            output[i] = (float)(a + (b - a) * frac);
        }
        return output;
    }
}
