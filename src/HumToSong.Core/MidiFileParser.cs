using System.Text;

namespace HumToSong.Core;

/// <summary>A single track of a parsed Standard MIDI File.</summary>
public sealed record MidiTrack(
    int Index,
    string? Name,
    IReadOnlyList<Note> Notes,
    IReadOnlyList<int> Channels);

/// <summary>
/// A parsed Standard MIDI File: header plus one note list per track.
/// Note times are in milliseconds, converted from ticks through the
/// file's tempo map (set-tempo meta events; 120 bpm when none present).
/// </summary>
public sealed record ParsedMidiFile(
    int Format,
    int TicksPerQuarterNote,
    IReadOnlyList<MidiTrack> Tracks);

/// <summary>
/// Dependency-free Standard MIDI File parser: format 0 and 1 (format 2
/// parses the same way — its tracks are independent songs, so the melody
/// heuristic just picks one), variable-length delta times, running status,
/// tempo map from set-tempo meta events, note-on/note-off (velocity 0
/// counts as note-off), and track-name meta events. No DryWetMIDI — plain
/// .NET, in the same spirit as <see cref="WavLoader"/>.
///
/// Not supported: SMPTE time division (ticks-per-frame instead of
/// ticks-per-quarter-note) — throws <see cref="InvalidDataException"/>.
/// </summary>
public static class MidiFileParser
{
    public static ParsedMidiFile Parse(string path)
    {
        using var stream = File.OpenRead(path);
        return Parse(stream);
    }

    public static ParsedMidiFile Parse(Stream stream)
    {
        using var memory = new MemoryStream();
        stream.CopyTo(memory);
        byte[] data = memory.ToArray();
        var reader = new Reader(data);

        // Header chunk: "MThd" <length> <format> <ntrks> <division>.
        if (reader.Remaining < 14 || reader.ReadFourCC() != "MThd")
            throw new InvalidDataException("Not a MIDI file (missing MThd header).");
        int headerLength = reader.ReadInt32();
        if (headerLength < 6)
            throw new InvalidDataException($"MIDI header length {headerLength} is too short.");
        int format = reader.ReadUInt16();
        int trackCount = reader.ReadUInt16();
        int division = reader.ReadUInt16();
        reader.Skip(headerLength - 6); // header extensions, if any
        if (format is < 0 or > 2)
            throw new InvalidDataException($"Unsupported MIDI format {format} (need 0, 1 or 2).");
        if ((division & 0x8000) != 0)
            throw new InvalidDataException(
                "SMPTE time division (ticks-per-frame) is not supported; " +
                "only ticks-per-quarter-note files are.");
        if (division == 0)
            throw new InvalidDataException("MIDI division is 0 (no ticks per quarter note).");

        var tracks = new List<MidiTrack>(trackCount);
        var tempoChanges = new List<(long Tick, int MicrosecondsPerQuarter)>();
        for (int t = 0; t < trackCount; t++)
        {
            if (reader.Remaining < 8 || reader.ReadFourCC() != "MTrk")
                throw new InvalidDataException($"Track {t}: missing MTrk chunk.");
            int trackLength = reader.ReadInt32();
            if (trackLength < 0 || trackLength > reader.Remaining)
                throw new InvalidDataException($"Track {t}: length {trackLength} overruns the file.");
            tracks.Add(ParseTrack(reader, t, trackLength, tempoChanges));
        }

        var tempoMap = new TempoMap(division, tempoChanges);
        // Convert each track's tick-based notes to milliseconds now that
        // the full tempo map (which may live in a later track) is known.
        var converted = tracks.Select(t => t with
        {
            Notes = t.Notes
                .Select(n => n with
                {
                    StartMs = (int)Math.Round(tempoMap.TickToMs(n.StartMs)),
                    DurationMs = Math.Max(1, (int)Math.Round(
                        tempoMap.TickToMs(n.StartMs + n.DurationMs) - tempoMap.TickToMs(n.StartMs))),
                })
                .OrderBy(n => n.StartMs)
                .ThenBy(n => n.MidiNote)
                .ToList(),
        }).ToList();

        return new ParsedMidiFile(format, division, converted);
    }

    /// <summary>
    /// Parses one track chunk. Notes are returned with tick counts stored
    /// in <see cref="Note.StartMs"/> / <see cref="Note.DurationMs"/>
    /// (converted to real milliseconds by the caller, once the tempo map
    /// is complete).
    /// </summary>
    private static MidiTrack ParseTrack(
        Reader reader, int index, int length, List<(long Tick, int MicrosecondsPerQuarter)> tempoChanges)
    {
        long trackEnd = reader.Position + length;
        long tick = 0;
        string? name = null;
        var channels = new HashSet<int>();
        // Open note-ons, keyed by (channel, note); a stack handles the
        // same pitch being re-struck before its earlier note-off.
        var open = new Dictionary<(int Channel, int Note), Stack<long>>();
        var notes = new List<Note>();
        int? runningStatus = null;

        while (reader.Position < trackEnd)
        {
            tick += reader.ReadVariableLength();
            if (reader.Position >= trackEnd)
                throw new InvalidDataException($"Track {index}: event at end of track chunk.");
            int b0 = reader.ReadByte();

            if (b0 == 0xFF)
            {
                // Meta event: 0xFF <type> <length VLQ> <bytes>.
                int type = reader.ReadByte();
                int metaLength = reader.ReadVariableLength();
                if (metaLength < 0 || metaLength > trackEnd - reader.Position)
                    throw new InvalidDataException($"Track {index}: meta event overruns the track.");
                long payloadStart = reader.Position;
                if (type == 0x03) // track name
                    name = Encoding.Latin1.GetString(reader.ReadBytes(metaLength));
                else if (type == 0x51 && metaLength == 3) // set tempo, µs per quarter
                    tempoChanges.Add((tick,
                        (reader.ReadByte() << 16) | (reader.ReadByte() << 8) | reader.ReadByte()));
                else if (type == 0x2F) // end of track
                    break;
                reader.Position = payloadStart + metaLength;
            }
            else if (b0 is 0xF0 or 0xF7)
            {
                // SysEx: <length VLQ> <bytes>. Running status is cleared.
                int sysexLength = reader.ReadVariableLength();
                if (sysexLength < 0 || sysexLength > trackEnd - reader.Position)
                    throw new InvalidDataException($"Track {index}: SysEx event overruns the track.");
                reader.Skip(sysexLength);
                runningStatus = null;
            }
            else
            {
                int status;
                int data1;
                if ((b0 & 0x80) != 0)
                {
                    // A real status byte.
                    status = b0;
                    runningStatus = status;
                    data1 = reader.ReadByte();
                }
                else
                {
                    // Running status: this byte is already the first data byte.
                    if (runningStatus is null)
                        throw new InvalidDataException(
                            $"Track {index}: data byte with no running status at tick {tick}.");
                    status = runningStatus.Value;
                    data1 = b0;
                }

                int kind = status & 0xF0;
                int channel = status & 0x0F;
                channels.Add(channel);
                int data2 = kind is 0xC0 or 0xD0
                    ? -1 // program change / channel pressure: 1 data byte
                    : reader.ReadByte();

                switch (kind)
                {
                    case 0x90 when data2 > 0: // note-on
                        var key = (channel, data1);
                        if (!open.TryGetValue(key, out var stack))
                            open[key] = stack = new Stack<long>();
                        stack.Push(tick);
                        break;
                    case 0x80: // note-off
                    case 0x90: // note-on with velocity 0 = note-off
                        var offKey = (channel, data1);
                        if (open.TryGetValue(offKey, out var offStack) && offStack.Count > 0)
                        {
                            long start = offStack.Pop();
                            notes.Add(new Note(data1, (int)start, (int)(tick - start)));
                        }
                        // A note-off with no matching note-on is ignored.
                        break;
                    // 0xA0 aftertouch, 0xB0 control change, 0xC0 program
                    // change, 0xD0 channel pressure, 0xE0 pitch bend:
                    // parsed (and skipped) above; nothing to record.
                }
            }
        }

        // Close any notes left hanging at the end of the track.
        foreach (var ((_, note), stack) in open)
            while (stack.Count > 0)
            {
                long start = stack.Pop();
                notes.Add(new Note(note, (int)start, (int)(tick - start)));
            }

        return new MidiTrack(index, name,
            notes.OrderBy(n => n.StartMs).ThenBy(n => n.MidiNote).ToList(),
            channels.OrderBy(c => c).ToList());
    }

    /// <summary>
    /// Tempo map: set-tempo events (µs per quarter note) at tick positions.
    /// Converts ticks to milliseconds by walking the tempo segments.
    /// </summary>
    private sealed class TempoMap
    {
        private readonly int _ticksPerQuarter;
        // (startTick, µsPerQuarter, startMs) — one entry per tempo segment.
        private readonly List<(long Tick, int MicrosecondsPerQuarter, double StartMs)> _segments;

        public TempoMap(int ticksPerQuarter, List<(long Tick, int MicrosecondsPerQuarter)> changes)
        {
            _ticksPerQuarter = ticksPerQuarter;
            // Later events at the same tick win; default 120 bpm (500,000 µs).
            var byTick = new SortedDictionary<long, int> { [0] = 500_000 };
            foreach (var (tick, us) in changes)
                byTick[tick] = us;

            _segments = new List<(long, int, double)>();
            double ms = 0;
            long prevTick = 0;
            int prevUs = 500_000;
            foreach (var (tick, us) in byTick)
            {
                ms += (tick - prevTick) * (prevUs / 1000.0) / _ticksPerQuarter;
                _segments.Add((tick, us, ms));
                prevTick = tick;
                prevUs = us;
            }
        }

        public double TickToMs(long tick)
        {
            // Binary search for the last segment starting at or before tick.
            int lo = 0, hi = _segments.Count - 1;
            while (lo < hi)
            {
                int mid = (lo + hi + 1) / 2;
                if (_segments[mid].Tick <= tick) lo = mid; else hi = mid - 1;
            }
            var (startTick, us, startMs) = _segments[lo];
            return startMs + (tick - startTick) * (us / 1000.0) / _ticksPerQuarter;
        }
    }

    /// <summary>Bounds-checked cursor over the file bytes.</summary>
    private sealed class Reader
    {
        private readonly byte[] _data;
        public long Position { get; set; }
        public long Remaining => _data.Length - Position;

        public Reader(byte[] data) => _data = data;

        public int ReadByte()
        {
            if (Position >= _data.Length)
                throw new InvalidDataException("Unexpected end of MIDI file.");
            return _data[Position++];
        }

        public byte[] ReadBytes(int count)
        {
            if (count < 0 || count > Remaining)
                throw new InvalidDataException("Unexpected end of MIDI file.");
            var bytes = new byte[count];
            Array.Copy(_data, Position, bytes, 0, count);
            Position += count;
            return bytes;
        }

        public string ReadFourCC() => Encoding.ASCII.GetString(ReadBytes(4));

        public int ReadUInt16() => (ReadByte() << 8) | ReadByte();

        public int ReadInt32() =>
            (ReadByte() << 24) | (ReadByte() << 16) | (ReadByte() << 8) | ReadByte();

        public void Skip(long count)
        {
            if (count < 0 || count > Remaining)
                throw new InvalidDataException("Unexpected end of MIDI file.");
            Position += count;
        }

        /// <summary>Reads a variable-length quantity (up to 4 bytes).</summary>
        public int ReadVariableLength()
        {
            int value = 0;
            for (int i = 0; i < 4; i++)
            {
                int b = ReadByte();
                value = (value << 7) | (b & 0x7F);
                if ((b & 0x80) == 0) return value;
            }
            throw new InvalidDataException("Variable-length quantity longer than 4 bytes.");
        }
    }
}
