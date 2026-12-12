import io
import os
import struct
import unittest

import au
from au import AudioError, BLOCK_SIZE, GROUP_SIZE, MAX_BYTES, REPAIR_TAIL, Recording, UNKNOWN


class ShortReads(io.BytesIO):
    """Blocking-ish stream that always hands back at most *cap* bytes."""

    def __init__(self, data, cap=3):
        super().__init__(data)
        self.cap = cap

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.cap
        return super().read(min(n, self.cap))


class CountingStream(io.BytesIO):
    """Seekable stream counting the bytes actually returned by read()."""

    def __init__(self, data, cap=4096):
        super().__init__(data)
        self.bytes_read = 0
        self.cap = cap

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.cap
        piece = super().read(min(n, self.cap))
        self.bytes_read += len(piece)
        return piece


class Sink:
    def __init__(self):
        self.chunks = []

    def write(self, data):
        if not isinstance(data, (bytes, bytearray)):
            raise TypeError('bytes required')
        self.chunks.append(bytes(data))
        return len(data)

    @property
    def called(self):
        return bool(self.chunks)

    @property
    def data(self):
        return b''.join(self.chunks)


def make_source(body, rate=44100, channels=3, encoding=3, *, size=None,
                annotation=b'notes\0', unknown=False):
    start = 24 + len(annotation)
    declared = UNKNOWN if unknown else (len(body) if size is None else size)
    header = struct.pack('>4s5I', b'.snd', start, declared, encoding, rate, channels)
    return header + annotation + body


def pcm16_body(frames, channels=3):
    return b''.join(struct.pack('>' + 'h' * channels, *frame) for frame in frames)


def publish(body, rate=44100, channels=3, **source_kwargs):
    src = ShortReads(make_source(body, rate, channels, **source_kwargs))
    audio_sink, repair_sink = Sink(), Sink()
    result = au.publish_protected(src, audio_sink, repair_sink)
    assert result is None
    assert len(audio_sink.chunks) == 1 and len(repair_sink.chunks) == 1
    return audio_sink.data, repair_sink.data


def canonical_header(rate, channels, body_len):
    return struct.pack('>4s5I', b'.snd', 24, body_len, 3, rate, channels)


class PublishTests(unittest.TestCase):
    def test_near_limit_three_channel_short_reads(self):
        channels, rate = 3, 48000
        frame_count = ((MAX_BYTES - 1000) // (channels * 2))
        frames = [
            tuple((i * 7919 + c * 104729) % 65536 - 32768 for c in range(channels))
            for i in range(frame_count)
        ]
        body = pcm16_body(frames, channels)
        self.assertLessEqual(len(body), MAX_BYTES)
        self.assertGreater(len(body), MAX_BYTES - 4096)

        audio, repair = publish(body, rate, channels)

        # Exact canonical AU: 24-byte header, explicit length, no annotation/tail.
        self.assertEqual(audio[:24], canonical_header(rate, channels, len(body)))
        self.assertEqual(len(audio), 24 + len(body))
        self.assertEqual(audio[24:], body)

        # Samples survive a round trip through the ordinary decoder.
        decoded = list(Recording(io.BytesIO(audio)).frames())
        self.assertEqual(decoded, frames)
        # Channel order and extreme amplitudes are preserved.
        self.assertEqual(decoded[0], frames[0])
        self.assertEqual(decoded[-1], frames[-1])

        # Repair package fits body/2 + 128 KiB.
        self.assertLessEqual(len(repair), len(body) // 2 + REPAIR_TAIL)

        # A healthy copy reads back every byte with an empty damage list.
        block_count = (len(body) + BLOCK_SIZE - 1) // BLOCK_SIZE
        for tile in (0, 1, block_count // 2, block_count - 1):
            audio_stream = CountingStream(audio, cap=123)
            repair_stream = CountingStream(repair, cap=77)
            data, damaged = au.read_protected_tile(audio_stream, repair_stream, tile)
            start = tile * BLOCK_SIZE
            self.assertEqual(data, body[start:start + len(data)])
            self.assertEqual(damaged, ())
            total = audio_stream.bytes_read + repair_stream.bytes_read
            self.assertLessEqual(total, 80 << 10)

    def test_zero_frames(self):
        audio, repair = publish(b'', rate=8000, channels=1)
        self.assertEqual(audio, canonical_header(8000, 1, 0))
        self.assertLessEqual(len(repair), REPAIR_TAIL)
        with self.assertRaises(AudioError):
            au.read_protected_tile(CountingStream(audio), CountingStream(repair), 0)

    def test_legacy_encodings_and_unknown_length(self):
        # μ-law stereo fixture values from demo.py.
        mulaw_frames = [(0, 0), (32124, -32124)]
        src_body = b'\xff\x7f\x80\x00'
        raw = make_source(src_body, 8000, 2, encoding=1)
        sinks = Sink(), Sink()
        self.assertIsNone(au.publish_protected(ShortReads(raw), sinks[0], sinks[1]))
        self.assertEqual(list(Recording(io.BytesIO(sinks[0].data)).frames()), mulaw_frames)

        # Signed 8-bit becomes 16-bit scale, unknown declared length.
        raw = make_source(b'\x80\x7f\x01\xfe', 16000, 2, encoding=2, unknown=True)
        sinks = Sink(), Sink()
        au.publish_protected(ShortReads(raw, cap=1), sinks[0], sinks[1])
        self.assertEqual(
            list(Recording(io.BytesIO(sinks[0].data)).frames()),
            [(-32768, 32512), (256, -512)])

    def test_format_tail_and_limit_errors_emit_nothing(self):
        good_body = pcm16_body([(1, 2, 3)], 3)
        # Unsupported encoding.
        bad = make_source(good_body, encoding=4)
        sinks = Sink(), Sink()
        with self.assertRaises(AudioError):
            au.publish_protected(io.BytesIO(bad), sinks[0], sinks[1])
        self.assertFalse(sinks[0].called or sinks[1].called)
        # Trailing byte after declared length.
        tailed = make_source(good_body) + b'!'
        sinks = Sink(), Sink()
        with self.assertRaises(AudioError):
            au.publish_protected(io.BytesIO(tailed), sinks[0], sinks[1])
        self.assertFalse(sinks[0].called or sinks[1].called)
        # Oversize declared body.
        huge = make_source(b'\0\0', size=MAX_BYTES + 2)
        sinks = Sink(), Sink()
        with self.assertRaises(AudioError):
            au.publish_protected(io.BytesIO(huge), sinks[0], sinks[1])
        self.assertFalse(sinks[0].called or sinks[1].called)
        # Unknown-length stream overrunning the budget.
        over = make_source(b'\x00' * (MAX_BYTES + 6), channels=3, unknown=True)
        sinks = Sink(), Sink()
        with self.assertRaises(AudioError):
            au.publish_protected(io.BytesIO(over), sinks[0], sinks[1])
        self.assertFalse(sinks[0].called or sinks[1].called)

    def test_io_error_propagates_and_partial_output_allowed(self):
        class Boom(io.BytesIO):
            def read(self, n=-1):
                raise OSError('disk gone')

        sinks = Sink(), Sink()
        with self.assertRaises(OSError):
            au.publish_protected(Boom(make_source(b'', channels=1)), sinks[0], sinks[1])

        class LeakySink:
            def write(self, data):
                raise OSError('pipe broken')

        with self.assertRaises(OSError):
            au.publish_protected(
                ShortReads(make_source(pcm16_body([(1,)], 1), channels=1)),
                LeakySink(), Sink())


class ProtectedTileTests(unittest.TestCase):
    def setUp(self):
        self.channels, self.rate = 3, 44100
        frame_count = ((MAX_BYTES - 4096) // (self.channels * 2))
        self.frames = [
            tuple((i * 3571 + c * 65521) % 65536 - 32768 for c in range(self.channels))
            for i in range(frame_count)
        ]
        self.body = pcm16_body(self.frames, self.channels)
        self.audio, self.repair = publish(self.body, self.rate, self.channels)
        self.block_count = (len(self.body) + BLOCK_SIZE - 1) // BLOCK_SIZE
        self.group_count = (self.block_count + GROUP_SIZE - 1) // GROUP_SIZE

    def streams(self, audio=None, repair=None, cap=511):
        return (CountingStream(self.audio if audio is None else audio, cap),
                CountingStream(self.repair if repair is None else repair, cap))

    def test_two_corrupted_full_blocks_recovered_with_budget(self):
        group = 3
        first = group * GROUP_SIZE
        copy = bytearray(self.audio)
        for local in (2, 9):
            offset = 24 + (first + local) * BLOCK_SIZE
            copy[offset] ^= 0xA5
            copy[offset + 100] ^= 0x0F
        tile = first + 9
        audio_stream, repair_stream = self.streams(bytes(copy))
        data, damaged = au.read_protected_tile(audio_stream, repair_stream, tile)
        want = self.body[tile * BLOCK_SIZE:(tile + 1) * BLOCK_SIZE]
        self.assertEqual(data, want)
        self.assertEqual(damaged, (first + 2, first + 9))
        total = audio_stream.bytes_read + repair_stream.bytes_read
        self.assertLessEqual(total, 80 << 10)
        # The healthy block in the same group also reads back untouched.
        audio_stream, repair_stream = self.streams(bytes(copy))
        healthy = first + 0
        data, damaged = au.read_protected_tile(audio_stream, repair_stream, healthy)
        self.assertEqual(data, self.body[healthy * BLOCK_SIZE:(healthy + 1) * BLOCK_SIZE])
        self.assertEqual(damaged, (first + 2, first + 9))

    def test_second_publication_same_header_forces_rejection(self):
        group = 3
        first = group * GROUP_SIZE
        copy = bytearray(self.audio)
        for local in (2, 9):
            offset = 24 + (first + local) * BLOCK_SIZE
            copy[offset] ^= 0xA5
        # A second, legal publication with identical header but different
        # original bytes for another tile in the same group.
        other_body = bytearray(self.body)
        other_offset = (first + 5) * BLOCK_SIZE
        other_body[other_offset] ^= 0x5A
        other_audio, other_repair = publish(bytes(other_body), self.rate, self.channels)
        self.assertEqual(other_audio[:24], self.audio[:24])  # headers indistinguishable
        audio_stream = CountingStream(bytes(copy))
        repair_stream = CountingStream(other_repair)
        with self.assertRaises(AudioError) as caught:
            au.read_protected_tile(audio_stream, repair_stream, first + 9)
        self.assertEqual(str(caught.exception), 'unrecoverable group')

    def test_truncated_last_block_plus_corrupted_neighbour(self):
        last_group = self.group_count - 1
        first = last_group * GROUP_SIZE
        last_tile = self.block_count - 1
        original_last_len = min(BLOCK_SIZE, len(self.body) - last_tile * BLOCK_SIZE)
        self.assertLess(original_last_len, BLOCK_SIZE)

        neighbour = last_tile - 1
        copy = bytearray(self.audio)
        offset = 24 + neighbour * BLOCK_SIZE
        copy[offset + 7] ^= 0x3C
        # Drop the final 300 bytes: the last tile loses its tail.
        copy = copy[:len(copy) - 300]

        audio_stream, repair_stream = self.streams(bytes(copy))
        data, damaged = au.read_protected_tile(audio_stream, repair_stream, last_tile)
        self.assertEqual(len(data), original_last_len)
        self.assertEqual(
            data,
            self.body[last_tile * BLOCK_SIZE:last_tile * BLOCK_SIZE + original_last_len])
        self.assertEqual(damaged, tuple(sorted((neighbour, last_tile))))
        self.assertLessEqual(
            audio_stream.bytes_read + repair_stream.bytes_read, 80 << 10)

    def test_three_bad_group_rejected_then_healthy_group_on_same_streams(self):
        bad_group = 5
        first = bad_group * GROUP_SIZE
        copy = bytearray(self.audio)
        for local in (0, 4, 15):
            offset = 24 + (first + local) * BLOCK_SIZE
            copy[offset + 1] ^= 0xFF
        audio_stream = CountingStream(bytes(copy), cap=99)
        repair_stream = CountingStream(self.repair, cap=99)
        with self.assertRaises(AudioError) as caught:
            au.read_protected_tile(audio_stream, repair_stream, first)
        self.assertEqual(str(caught.exception), 'unrecoverable group')
        self.assertLessEqual(
            audio_stream.bytes_read + repair_stream.bytes_read, 80 << 10)

        # Same stream pair, different (healthy) group must still work. The
        # read budget applies per call, so reset the counters first.
        audio_stream.bytes_read = 0
        repair_stream.bytes_read = 0
        healthy_group = 6
        h_first = healthy_group * GROUP_SIZE
        tile = h_first + 3
        data, damaged = au.read_protected_tile(audio_stream, repair_stream, tile)
        self.assertEqual(data, self.body[tile * BLOCK_SIZE:(tile + 1) * BLOCK_SIZE])
        self.assertEqual(damaged, ())
        self.assertLessEqual(
            audio_stream.bytes_read + repair_stream.bytes_read, 80 << 10)

        # And a healthy tile inside the damaged group itself is refused too.
        with self.assertRaises(AudioError):
            au.read_protected_tile(audio_stream, repair_stream, first + 1)

    def test_single_bad_block_and_missing_whole_block(self):
        group = 1
        first = group * GROUP_SIZE
        tile = first + 6
        copy = bytearray(self.audio)
        copy[24 + tile * BLOCK_SIZE + 2] ^= 0x01
        audio_stream, repair_stream = self.streams(bytes(copy), cap=17)
        data, damaged = au.read_protected_tile(audio_stream, repair_stream, tile)
        self.assertEqual(data, self.body[tile * BLOCK_SIZE:(tile + 1) * BLOCK_SIZE])
        self.assertEqual(damaged, (tile,))

        # Whole tiles missing: truncate the file at tile 14's start so the
        # last two tiles (14, 15) of this full group are entirely absent.
        tile = first + 14
        cut = 24 + tile * BLOCK_SIZE
        audio_stream, repair_stream = self.streams(bytes(self.audio[:cut]), cap=17)
        data, damaged = au.read_protected_tile(audio_stream, repair_stream, tile)
        self.assertEqual(data, self.body[tile * BLOCK_SIZE:(tile + 1) * BLOCK_SIZE])
        self.assertEqual(damaged, (first + 14, first + 15))

    def test_out_of_range_header_tail_and_repair_validation(self):
        audio_stream, repair_stream = self.streams()
        for bad_tile in (-1, self.block_count, self.block_count + 100):
            with self.assertRaises(AudioError):
                au.read_protected_tile(
                    CountingStream(self.audio), CountingStream(self.repair), bad_tile)

        # Header mismatch: same length but another rate.
        wrong_header = bytearray(self.audio)
        struct.pack_into('>I', wrong_header, 16, self.rate + 1)
        with self.assertRaises(AudioError):
            au.read_protected_tile(
                CountingStream(bytes(wrong_header)), CountingStream(self.repair), 0)

        # Extra byte after the AU body is rejected.
        tailed = self.audio + b'X'
        with self.assertRaises(AudioError):
            au.read_protected_tile(CountingStream(tailed), CountingStream(self.repair), 0)

        # Truncated / corrupted repair packages.
        for broken in (self.repair[:-1], self.repair[:63], b'X' * len(self.repair)):
            with self.assertRaises(AudioError):
                au.read_protected_tile(
                    CountingStream(self.audio), CountingStream(broken), 0)
        tampered = bytearray(self.repair)
        tampered[70] ^= 0x01  # corrupt a CRC entry
        with self.assertRaises(AudioError):
            au.read_protected_tile(
                CountingStream(self.audio), CountingStream(bytes(tampered)), 0)

    def test_double_damage_inside_short_final_group(self):
        last_group = self.group_count - 1
        first = last_group * GROUP_SIZE
        # Need at least two tiles in the final group for this scenario.
        self.assertGreaterEqual(self.block_count - first, 2)
        last_tile = self.block_count - 1
        neighbour = last_tile - 1
        copy = bytearray(self.audio)
        # Corrupt both a full tile and the (short) final tile.
        copy[24 + neighbour * BLOCK_SIZE + 3] ^= 0x66
        last_offset = 24 + last_tile * BLOCK_SIZE
        copy[last_offset] ^= 0x99
        audio_stream, repair_stream = self.streams(bytes(copy), cap=5)
        data, damaged = au.read_protected_tile(audio_stream, repair_stream, last_tile)
        last_len = min(BLOCK_SIZE, len(self.body) - last_tile * BLOCK_SIZE)
        self.assertEqual(
            data, self.body[last_tile * BLOCK_SIZE:last_tile * BLOCK_SIZE + last_len])
        self.assertEqual(damaged, tuple(sorted((neighbour, last_tile))))
        # The recovered full neighbour is correct too.
        audio_stream, repair_stream = self.streams(bytes(copy), cap=5)
        data, damaged = au.read_protected_tile(audio_stream, repair_stream, neighbour)
        self.assertEqual(
            data, self.body[neighbour * BLOCK_SIZE:(neighbour + 1) * BLOCK_SIZE])

    def test_io_errors_propagate(self):
        class Boom(io.BytesIO):
            def read(self, n=-1):
                raise OSError('nope')

        with self.assertRaises(OSError):
            au.read_protected_tile(Boom(self.audio), CountingStream(self.repair), 0)
        with self.assertRaises(OSError):
            au.read_protected_tile(CountingStream(self.audio), Boom(self.repair), 0)

    def test_repeated_calls_are_independent(self):
        group = 2
        first = group * GROUP_SIZE
        copy = bytearray(self.audio)
        copy[24 + (first + 1) * BLOCK_SIZE] ^= 0x77
        audio_stream = CountingStream(bytes(copy), cap=333)
        repair_stream = CountingStream(self.repair, cap=333)
        for _ in range(4):
            data, damaged = au.read_protected_tile(
                audio_stream, repair_stream, first + 1)
            tile = first + 1
            self.assertEqual(data, self.body[tile * BLOCK_SIZE:(tile + 1) * BLOCK_SIZE])
            self.assertEqual(damaged, (tile,))
        # Switching groups on the same pair works regardless of prior position.
        data, damaged = au.read_protected_tile(audio_stream, repair_stream, 0)
        self.assertEqual(data, self.body[:BLOCK_SIZE])
        self.assertEqual(damaged, ())


if __name__ == '__main__':
    unittest.main(verbosity=2)
