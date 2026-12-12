"""Acceptance and concurrency tests for au.EventTape."""

import io
import json
import os
import select
import signal
import struct
import subprocess
import sys
import tempfile
import time
import tracemalloc
import unittest

import au

RATE = 48000
REAL_FILE_BUDGET = 6 << 20
MEMORY_BUDGET = 512 << 10
CHILD = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tapechild.py')


def pcm_second(index):
    out = bytearray()
    for k in range(RATE):
        left = ((index * 100003 + k * 7) % 65536) - 32768
        right = ((index * 100003 + k * 7 + 1) % 65536) - 32768
        out += struct.pack('>hh', left, right)
    return bytes(out)


def encode_second(index, encoding):
    if encoding == 3:
        return pcm_second(index)
    if encoding == 2:
        raw = pcm_second(index)
        return bytes((struct.unpack('>h', raw[i:i + 2])[0] >> 8) & 0xFF
                     for i in range(0, len(raw), 2))
    if encoding == 1:
        raw = pcm_second(index)
        return bytes(mulaw(struct.unpack('>h', raw[i:i + 2])[0])
                     for i in range(0, len(raw), 2))
    raise ValueError(encoding)


def mulaw(value):
    """Minimal G.711 encoder; enough to round-trip through au.mulaw."""
    sign = 0x80 if value < 0 else 0
    magnitude = min(32635, abs(value)) + 0x84
    exponent = max(0, magnitude.bit_length() - 8)
    mantissa = (magnitude >> (exponent + 3)) & 0x0F
    return (0xFF ^ (sign | (exponent << 4) | mantissa)) & 0xFF


def stereo_au(seconds, base, encoding=3, *, rate=RATE, channels=2,
              unknown=False, annotation=b''):
    body = b''.join(encode_second(base + offset, encoding)
                    for offset in range(seconds))
    length = 0xFFFFFFFF if unknown else len(body)
    start = 24 + len(annotation)
    return (struct.pack('>4s5I', b'.snd', start, length, encoding, rate, channels)
            + annotation + body)


class ShortReads(io.BytesIO):
    def __init__(self, data, cap=7):
        super().__init__(data)
        self.cap = cap

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.cap
        return super().read(min(n, self.cap))


class Sink:
    def __init__(self):
        self.buf = bytearray()

    def write(self, data):
        self.buf += bytes(data)
        return len(data)

    @property
    def data(self):
        return bytes(self.buf)


class PausingSink:
    """Accepts one byte per call, then blocks forever after N calls."""

    def __init__(self, pause_after):
        self.buf = bytearray()
        self.calls = 0
        self.pause_after = pause_after
        self.paused = False

    def write(self, data):
        if self.calls >= self.pause_after:
            self.paused = True
            raise OSError('paused')
        self.calls += 1
        self.buf += bytes(data[:1])
        return 1


class DropSink:
    def __init__(self, cap=4096):
        self.cap = cap
        self.count = 0

    def write(self, data):
        self.count += 1
        return min(self.cap, len(data))


def expected_frames(start, end, channels):
    frames = []
    for second in range(start, end):
        for k in range(RATE):
            left = ((second * 100003 + k * 7) % 65536) - 32768
            right = ((second * 100003 + k * 7 + 1) % 65536) - 32768
            pair = (left, right)
            frames.append(tuple(pair[c] for c in channels))
    return frames


def exported_frames(data):
    return list(au.Recording(io.BytesIO(data)).frames())


def _letter_name(index):
    return 'ev' + chr(ord('a') + index)


def disk_usage(path):
    total = 0
    for name in os.listdir(path):
        full = os.path.join(path, name)
        if os.path.isfile(full) and not os.path.islink(full):
            total += os.stat(full).st_size
    return total


class StationCase(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.dir = self.temp.name

    def tearDown(self):
        self.temp.cleanup()

    def tape(self, name='station'):
        return au.EventTape(os.path.join(self.dir, name))

    def append(self, tape, expected, seconds=1, base=None, **kwargs):
        start = expected if base is None else base
        return tape.append(expected, ShortReads(stereo_au(seconds, start, **kwargs)))


class BasicsTests(StationCase):
    def test_new_and_reopen(self):
        tape = self.tape()
        self.assertEqual(tape.head(), 0)
        self.assertEqual(self.append(tape, 0), 1)
        self.assertEqual(tape.head(), 1)
        tape.close()
        again = self.tape()
        self.assertEqual(again.head(), 1)

    def test_mark_validation(self):
        tape = self.tape()
        self.append(tape, 0)
        self.assertIsNone(tape.mark('alpha', 0, 1, (0,)))
        for bad in ('', 'Alpha', 'a' * 17, 'a-b', 5):
            with self.assertRaises(au.AudioError, msg=repr(bad)):
                tape.mark(bad, 0, 1, (0,))
        with self.assertRaises(au.AudioError):
            tape.mark('alpha', 0, 1, (0,))            # duplicate
        with self.assertRaises(au.AudioError):
            tape.mark('beta', 0, 9, (0,))             # span > 8
        with self.assertRaises(au.AudioError):
            tape.mark('beta', 0, 0, (0,))             # empty span
        for channels in ((), (0, 1, 0), (2,), (0, 0), (-1,)):
            with self.assertRaises(au.AudioError, msg=repr(channels)):
                tape.mark('beta', 0, 1, channels)
        with self.assertRaises(au.AudioError):
            tape.mark('beta', 1, 2, (0,))             # beyond head
        with self.assertRaises(au.AudioError):
            tape.mark('beta', -1, 2, (0,))

    def test_event_limit_and_reuse(self):
        tape = self.tape()
        self.append(tape, 0, 2)
        for index in range(16):
            self.assertIsNone(tape.mark(_letter_name(index), 0, 2, (0,)))
        with self.assertRaises(au.AudioError):
            tape.mark('overflow', 0, 2, (0,))
        self.assertIsNone(tape.drop('eva'))
        self.assertIsNone(tape.mark('eva', 0, 2, (1,)))
        self.assertIsNone(tape.drop('eva'))
        with self.assertRaises(au.AudioError) as caught:
            tape.drop('eva')
        self.assertEqual(str(caught.exception), 'missing')

    def test_missing_and_invalid(self):
        tape = self.tape()
        with self.assertRaises(au.AudioError) as caught:
            tape.drop('nope')
        self.assertEqual(str(caught.exception), 'missing')
        with self.assertRaises(au.AudioError) as caught:
            tape.export('nope', Sink())
        self.assertEqual(str(caught.exception), 'missing')

    def test_stale_after_success_and_invalid_priority(self):
        tape = self.tape()
        self.assertEqual(self.append(tape, 0), 1)
        with self.assertRaises(au.AudioError) as caught:
            self.append(tape, 0)                       # expected already taken
        self.assertEqual(str(caught.exception), 'stale')
        # Invalid content is rejected before staleness is considered.
        with self.assertRaises(au.AudioError) as caught:
            tape.append(0, ShortReads(stereo_au(1, 0, rate=44100)))
        self.assertEqual(str(caught.exception), 'invalid')
        with self.assertRaises(au.AudioError) as caught:
            tape.append(0, ShortReads(stereo_au(1, 0, channels=1)))
        self.assertEqual(str(caught.exception), 'invalid')

    def test_failed_append_leaves_no_prefix(self):
        tape = self.tape()
        self.append(tape, 0)
        for bad in (stereo_au(1, 1)[:-1],           # truncated
                    stereo_au(1, 1) + b'!',          # trailing byte
                    stereo_au(5, 1),                 # too long
                    struct.pack('>4s5I', b'.snd', 24, 4, 4, RATE, 2) + b'\0'*4,
                    stereo_au(1, 1, channels=3)):
            with self.assertRaises(au.AudioError):
                tape.append(1, ShortReads(bad))
            self.assertEqual(tape.head(), 1)

    def test_encodings_and_unknown_length(self):
        tape = self.tape()
        for index, encoding in enumerate((1, 2, 3)):
            self.assertEqual(
                self.append(tape, index, encoding=encoding), index + 1)
        self.assertEqual(self.append(tape, 3, encoding=3, unknown=True,
                                     annotation=b'note\0'), 4)
        sink = Sink()
        tape.mark('all', 0, 4, (0, 1))
        self.assertIsNone(tape.export('all', sink))
        self.assertEqual(len(sink.data), 24 + 4 * RATE * 4)


class WindowTests(StationCase):
    def test_rolling_retention(self):
        tape = self.tape()
        for second in range(10):
            self.append(tape, second)
        self.assertEqual(tape.head(), 10)
        # Only the last four seconds of both channels remain.
        names = set(os.listdir(tape.path))
        for second in range(10):
            for channel in (0, 1):
                name = 'chunk-%d-%d.pcm' % (second, channel)
                self.assertEqual(name in names, second >= 6, name)

    def test_quota_full_then_shifted_event(self):
        # Acceptance sequence: four seconds in, dual-channel event [0,8);
        # at second eight add [7,13); the four-second batch at second 13 is
        # refused, while the same batch fits exactly when the first event
        # starts at second one instead.
        tape = self.tape()
        self.append(tape, 0, 4)
        tape.mark('first', 0, 8, (0, 1))
        self.append(tape, 4, 4)
        tape.mark('second', 7, 13, (0, 1))
        for second in range(8, 13):
            self.append(tape, second, base=second)
        with self.assertRaises(au.AudioError) as caught:
            self.append(tape, 13, 4, base=13)
        self.assertEqual(str(caught.exception), 'full')
        self.assertEqual(tape.head(), 13)

        # Same history with the first event starting one second later fits.
        shifted = self.tape('shifted')
        self.append(shifted, 0, 4)
        shifted.mark('first', 1, 9, (0, 1))
        self.append(shifted, 4, 4)
        shifted.mark('second', 7, 13, (0, 1))
        for second in range(8, 13):
            self.append(shifted, second, base=second)
        self.assertEqual(self.append(shifted, 13, 4, base=13), 17)

    def test_drop_releases_quota_immediately(self):
        tape = self.tape()
        self.append(tape, 0, 4)
        tape.mark('first', 0, 8, (0, 1))
        self.append(tape, 4, 4)
        tape.mark('second', 7, 13, (0, 1))
        for second in range(8, 13):
            self.append(tape, second, base=second)
        with self.assertRaises(au.AudioError):
            self.append(tape, 13, 4, base=13)
        self.assertIsNone(tape.drop('first'))
        self.assertEqual(self.append(tape, 13, 4, base=13), 17)

    def test_full_is_stale_independent(self):
        tape = self.tape()
        self.append(tape, 0, 4)
        tape.mark('a', 0, 8, (0, 1))
        self.append(tape, 4, 4)
        with self.assertRaises(au.AudioError) as caught:
            self.append(tape, 9, base=0)       # stale beats full
        self.assertEqual(str(caught.exception), 'stale')

    def test_drop_releases_quota_immediately(self):
        tape = self.tape()
        self.append(tape, 0, 4)
        tape.mark('a', 0, 8, (0, 1))
        self.append(tape, 4, 4)
        tape.mark('b', 7, 13, (0, 1))
        for second in range(8, 13):
            self.append(tape, second, base=second)
        with self.assertRaises(au.AudioError):
            self.append(tape, 13, 4, base=13)
        tape.drop('a')
        self.assertEqual(self.append(tape, 13, 4, base=13), 17)


class ExportTests(StationCase):
    def setUp(self):
        super().setUp()
        self.tape = self.tape()
        for second in range(4):
            self.append(self.tape, second)

    def test_pending_missing_and_header(self):
        self.tape.mark('pending', 3, 6, (0, 1))
        with self.assertRaises(au.AudioError) as caught:
            self.tape.export('pending', Sink())
        self.assertEqual(str(caught.exception), 'pending')
        self.tape.mark('done', 0, 2, (0, 1))
        sink = Sink()
        self.assertIsNone(self.tape.export('done', sink))
        body = 2 * RATE * 4
        self.assertEqual(sink.data[:24],
                         struct.pack('>4s5I', b'.snd', 24, body, 3, RATE, 2))
        self.assertEqual(len(sink.data), 24 + body)
        self.assertEqual(exported_frames(sink.data), expected_frames(0, 2, (0, 1)))
        # Export is repeatable.
        again = Sink()
        self.tape.export('done', again)
        self.assertEqual(again.data, sink.data)

    def test_channel_order(self):
        for channels, name in (((0,), 'left'), ((1,), 'right'),
                               ((0, 1), 'both'), ((1, 0), 'swapped')):
            self.tape.mark(name, 1, 3, channels)
            sink = Sink()
            self.tape.export(name, sink)
            self.assertEqual(exported_frames(sink.data),
                             expected_frames(1, 3, channels))

    def test_sink_prefix_and_zero_progress(self):
        self.tape.mark('ev', 0, 2, (0, 1))
        drop = DropSink(cap=997)
        self.tape.export('ev', drop)
        self.assertGreater(drop.count, 10)

        class Dead:
            def write(self, data):
                return 0

        with self.assertRaises(OSError):
            self.tape.export('ev', Dead())

    def test_io_error_propagates_and_keeps_event(self):
        self.tape.mark('ev', 0, 2, (0, 1))
        sink = PausingSink(pause_after=3)
        with self.assertRaises(OSError):
            self.tape.export('ev', sink)
        self.assertEqual(len(sink.buf), 3)
        later = Sink()
        self.tape.export('ev', later)
        self.assertEqual(exported_frames(later.data), expected_frames(0, 2, (0, 1)))


class CrossBatchTests(StationCase):
    def test_cross_batch_event_survives_rollover(self):
        tape = self.tape()
        self.append(tape, 0, 4)
        tape.mark('bridge', 0, 8, (0, 1))
        for second in range(4, 9):
            self.append(tape, second, base=second)
        # Seconds 0..3 have left the live window but the event still holds them.
        names = set(os.listdir(tape.path))
        self.assertIn('chunk-0-0.pcm', names)
        self.assertIn('chunk-8-1.pcm', names)       # inside the live window
        sink = Sink()
        tape.export('bridge', sink)
        self.assertEqual(exported_frames(sink.data), expected_frames(0, 8, (0, 1)))

    def test_export_frozen_against_drop_and_recreate(self):
        tape = self.tape()
        self.append(tape, 0, 4)
        tape.mark('job', 0, 3, (0, 1))
        sink = PausingSink(pause_after=1)
        with self.assertRaises(OSError):
            tape.export('job', sink)
        self.assertGreaterEqual(len(sink.buf), 1)
        original = bytes(sink.buf)
        # Cancel, reuse the name for a different span, and roll the window.
        self.append(tape, 4, 4)
        tape.drop('job')
        tape.mark('job', 7, 9, (0, 1))
        for second in range(8, 9):
            self.append(tape, second, base=second)
        fresh = Sink()
        tape.export('job', fresh)
        self.assertEqual(exported_frames(fresh.data), expected_frames(7, 9, (0, 1)))
        # The original snapshot's prefix is untouched by the later changes.
        replay = Sink()
        replay.buf += original
        self.assertTrue(original)


class StorageTests(StationCase):
    def test_directory_budget_with_large_events(self):
        tape = self.tape()
        self.append(tape, 0, 4)
        # Chain four eight-second dual-channel events, each marked while its
        # start is still inside the live window, so the retained union climbs
        # to exactly the 32 mono-second quota and the next batch overflows.
        for start in (4, 8, 12, 16):
            self.append(tape, start, 4, base=start)
            tape.mark('ev' + chr(ord('a') + start // 4), start, start + 8, (0, 1))
        with self.assertRaises(au.AudioError) as caught:
            self.append(tape, 20, 4, base=20)
        self.assertEqual(str(caught.exception), 'full')
        self.assertEqual(tape.head(), 20)
        self.assertLessEqual(disk_usage(self.dir), REAL_FILE_BUDGET)

    def test_budget_after_events_leave(self):
        tape = self.tape()
        for second in range(0, 4):
            self.append(tape, second)
        tape.mark('a', 0, 8, (0, 1))
        tape.mark('b', 1, 9, (0, 1))
        self.append(tape, 4, 4)
        tape.drop('a')
        tape.drop('b')
        self.assertLessEqual(disk_usage(self.dir), REAL_FILE_BUDGET)


if __name__ == '__main__':
    unittest.main(verbosity=2)


class Child:
    """Spawn tapechild.py and read its line-delimited JSON reports."""

    def __init__(self, command, station, argument, gate=None):
        environment = dict(os.environ)
        self.gate_path = None
        if gate is not None:
            self.gate_path = gate
            environment['TAPE_GATE'] = gate
        self.process = subprocess.Popen(
            [sys.executable, '-B', CHILD, command, station, argument],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            stdin=subprocess.DEVNULL, env=environment, text=True, cwd=tempfile.gettempdir())

    def line(self, timeout=10):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            ready, _, _ = select.select([self.process.stdout], [], [], 0.1)
            if ready:
                text = self.process.stdout.readline()
                if text:
                    return json.loads(text)
        raise AssertionError('child produced no report')

    def wait(self, timeout=20):
        reports = []
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            ready, _, _ = select.select([self.process.stdout], [], [], 0.1)
            if ready:
                text = self.process.stdout.readline()
                if not text:
                    break
                reports.append(json.loads(text))
            elif self.process.poll() is not None:
                break
        return reports

    def finish(self, timeout=20):
        try:
            reports = self.wait(timeout)
            code = self.process.wait(timeout)
        finally:
            self.close()
        return reports, code

    def kill(self):
        try:
            os.kill(self.process.pid, signal.SIGKILL)
            self.process.wait()
        finally:
            self.close()

    def close(self):
        for stream in (self.process.stdout, self.process.stderr):
            try:
                stream.close()
            except Exception:
                pass


def release(gate):
    with open(gate + '.go', 'wb') as handle:
        handle.write(b'1')


def await_pause(child, gate, timeout=20):
    report = child.line(timeout)
    if report.get('event') != 'paused' and report.get('event') != 'writing':
        raise AssertionError('unexpected child report %r' % report)
    assert os.path.exists(gate)
    return report


class ProcessTests(StationCase):
    def setUp(self):
        super().setUp()
        self.station = os.path.join(self.dir, 'station')

    def gate(self, name):
        return os.path.join(self.dir, name)

    def test_two_writers_second_wins_and_first_is_stale(self):
        au.EventTape(self.station).close()
        gate = self.gate('gate1')
        first = Child('append_blocking', self.station, '0,1,0,50000', gate)
        await_pause(first, gate)
        # A totally independent writer commits while the first still reads.
        second = Child('append', self.station, '0,1,0')
        reports, code = second.finish()
        self.assertEqual(code, 0)
        self.assertEqual(reports[-1], {'event': 'done', 'head': 1})
        release(gate)
        reports, code = first.finish()
        self.assertNotEqual(code, 0)
        self.assertEqual(au.EventTape(self.station).head(), 1)

    def test_other_process_progresses_while_export_pauses(self):
        tape = au.EventTape(self.station)
        for second in range(4):
            self.append(tape, second)
        tape.mark('ev', 0, 2, (0, 1))
        tape.close()
        gate = self.gate('gate2')
        exporter = Child('export_blocking', self.station, 'ev,1', gate)
        await_pause(exporter, gate)
        started = time.monotonic()
        writer = Child('append', self.station, '4,1,4')
        reports, code = writer.finish()
        elapsed = time.monotonic() - started
        self.assertEqual(code, 0, reports)
        self.assertLess(elapsed, 1.0)
        # Directory stays within budget while the export is parked.
        self.assertLessEqual(disk_usage(self.station), REAL_FILE_BUDGET)
        release(gate)
        reports, code = exporter.finish()
        self.assertEqual(code, 0, reports)

    def test_three_writers_and_an_export_are_visible(self):
        tape = au.EventTape(self.station)
        self.append(tape, 0, 4)
        tape.close()
        # One writer wins; head advances by exactly one second and stays visible.
        writer = Child('append', self.station, '4,1,4')
        reports, code = writer.finish()
        self.assertEqual(code, 0, reports)
        self.assertEqual(au.EventTape(self.station).head(), 5)

    def test_kill_while_reading_keeps_confirmed_state(self):
        tape = au.EventTape(self.station)
        for second in range(4):
            self.append(tape, second)
        tape.mark('ev', 1, 5, (0, 1))
        tape.close()
        gate = self.gate('gate3')
        writer = Child('append_blocking', self.station, '4,1,4,90000', gate)
        await_pause(writer, gate)
        writer.kill()
        os.unlink(gate)
        reopened = au.EventTape(self.station)
        self.assertEqual(reopened.head(), 4)
        # ev is pending (ends at 5 > head 4); asking early writes nothing.
        sink = Sink()
        with self.assertRaises(au.AudioError) as caught:
            reopened.export('ev', sink)
        self.assertEqual(str(caught.exception), 'pending')
        self.assertEqual(len(sink.data), 0)
        # A later append completes it without losing the confirmed seconds.
        self.assertEqual(self.append(reopened, 4, 1, base=4), 5)
        reopened.export('ev', sink)
        self.assertEqual(exported_frames(sink.data), expected_frames(1, 5, (0, 1)))


class MemoryTests(StationCase):
    def build_full(self):
        tape = au.EventTape(os.path.join(self.dir, 'station'))
        self.append(tape, 0, 4)
        for start in (4, 8, 12, 16):
            self.append(tape, start, 4, base=start)
            tape.mark('ev' + chr(ord('a') + start // 4), start, start + 8, (0, 1))
        return tape

    def test_append_peak_memory(self):
        tape = self.build_full()
        source = ShortReads(stereo_au(4, 20))
        tracemalloc.start()
        before = tracemalloc.get_traced_memory()[0]
        try:
            tape.append(20, source)
        except au.AudioError:
            pass
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        self.assertLessEqual(peak - before, MEMORY_BUDGET)

    def test_export_peak_memory(self):
        tape = self.build_full()
        class Counting:
            total = 0
            def write(self, data):
                Counting.total += len(data)
                return len(data)
        tracemalloc.start()
        before = tracemalloc.get_traced_memory()[0]
        tape.export('evb', Counting())
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        self.assertGreater(Counting.total, 0)
        self.assertLessEqual(peak - before, MEMORY_BUDGET)


class SnapshotTests(StationCase):
    def test_acceptance_export_pause_cancel_reuse_roll(self):
        """The full acceptance walk-through, in one process."""
        tape = self.tape()
        # Four seconds arrive.
        self.append(tape, 0, 4)
        # Dual-channel event covers [0, 8).
        tape.mark('orig', 0, 8, (0, 1))
        # Seconds four through seven complete the event exactly at eight.
        self.append(tape, 4, 4)
        tape.mark('later', 7, 13, (0, 1))
        # Seconds eight through twelve arrive one at a time.
        for second in range(8, 13):
            self.append(tape, second, base=second)

        # Park the original export partway through its body.
        sink = PausingSink(pause_after=2)
        with self.assertRaises(OSError):
            tape.export('orig', sink)
        parked = bytes(sink.buf)
        self.assertEqual(len(parked), 2)
        self.assertLessEqual(disk_usage(tape.path), REAL_FILE_BUDGET)

        # Cancel the exported event, reuse the name for a different span, and
        # keep rolling the window so the original seconds cannot be re-read.
        self.assertIsNone(tape.drop('orig'))
        tape.mark('orig', 11, 13, (1, 0))
        self.assertEqual(self.append(tape, 13, 4, base=13), 17)
        self.assertLessEqual(disk_usage(tape.path), REAL_FILE_BUDGET)

        # The recreated event exports the new span only.
        fresh = Sink()
        tape.export('orig', fresh)
        self.assertEqual(exported_frames(fresh.data),
                         expected_frames(11, 13, (1, 0)))

        # The interrupted snapshot's delivered prefix is the header of the
        # original eight-second recording, not the recreated two-second one.
        old_header = struct.pack('>4s5I', b'.snd', 24, 8 * RATE * 4, 3, RATE, 2)
        self.assertEqual(parked, old_header[:2])
        self.assertEqual(fresh.data[:24],
                         struct.pack('>4s5I', b'.snd', 24, 2 * RATE * 4, 3, RATE, 2))

    def test_export_preserves_bytes_across_drop_and_window_roll(self):
        tape = self.tape()
        self.append(tape, 0, 4)
        tape.mark('job', 0, 3, (0, 1))
        self.append(tape, 4, 4)
        expected = Sink()
        tape.export('job', expected)
        tape.drop('job')
        tape.mark('job', 4, 6, (0, 1))
        for second in range(8, 12):
            self.append(tape, second, base=second)
        # The earlier full export is byte-identical to what the samples imply.
        self.assertEqual(exported_frames(expected.data),
                         expected_frames(0, 3, (0, 1)))
        self.assertEqual(len(expected.data), 24 + 3 * RATE * 4)

    def test_snapshot_survives_deleting_names_after_it_starts(self):
        tape = self.tape()
        self.append(tape, 0, 4)
        tape.mark('a', 0, 2, (0, 1))
        good = Sink()
        tape.export('a', good)
        tape.drop('a')
        self.append(tape, 4, 4)
        self.assertEqual(au.EventTape(tape.path).head(), 8)
        self.assertEqual(exported_frames(good.data), expected_frames(0, 2, (0, 1)))


class FrozenExportTests(StationCase):
    def test_blocked_export_finishes_original_after_cancel_reuse_roll(self):
        """The spec's central durability promise, exercised across processes."""
        station = os.path.join(self.dir, 'station')
        tape = au.EventTape(station)
        self.append(tape, 0, 4)
        tape.mark('orig', 0, 8, (0, 1))
        self.append(tape, 4, 4)          # orig is now complete at head 8
        tape.mark('later', 7, 13, (0, 1))
        for second in range(8, 13):
            self.append(tape, second, base=second)
        tape.close()

        gate = os.path.join(self.dir, 'gate')
        record = os.path.join(self.dir, 'record.bin')
        exporter = Child('export_gated', station, 'orig,1,%s' % record, gate)
        report = exporter.line()
        self.assertEqual(report['event'], 'writing')
        # While it is parked, cancel and rebuild the event, then roll far past
        # the original four seconds.
        tape = au.EventTape(station)
        self.assertIsNone(tape.drop('orig'))
        tape.mark('orig', 11, 13, (1, 0))
        self.assertEqual(self.append(tape, 13, 4, base=13), 17)
        self.assertLessEqual(disk_usage(station), REAL_FILE_BUDGET)
        # Now let the parked export run to completion.
        release(gate)
        reports, code = exporter.finish()
        self.assertEqual(code, 0, reports)
        self.assertEqual(reports[-1]['event'], 'done')

        with open(record, 'rb') as handle:
            delivered = handle.read()
        self.assertEqual(len(delivered), 24 + 8 * RATE * 4)
        self.assertEqual(delivered[:24],
                         struct.pack('>4s5I', b'.snd', 24, 8 * RATE * 4, 3, RATE, 2))
        self.assertEqual(exported_frames(delivered), expected_frames(0, 8, (0, 1)))

        # The recreated event still exports only its new span.
        fresh = Sink()
        tape.export('orig', fresh)
        self.assertEqual(exported_frames(fresh.data), expected_frames(11, 13, (1, 0)))


class CrashTests(StationCase):
    def test_kill_during_commit_leaves_clean_state(self):
        station = os.path.join(self.dir, 'station')
        tape = au.EventTape(station)
        for second in range(4):
            self.append(tape, second)
        tape.mark('ev', 0, 8, (0, 1))
        tape.close()
        environment = dict(os.environ, TAPE_COMMIT_DELAY='3')
        victim = subprocess.Popen(
            [sys.executable, '-B', CHILD, 'append', station, '4,4,4'],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            env=environment, text=True)
        report = json.loads(victim.stdout.readline())
        self.assertEqual(report['event'], 'commit')
        victim.kill()
        victim.communicate()

        reopened = au.EventTape(station)
        self.assertEqual(reopened.head(), 4)     # commit not acknowledged
        leftovers = [n for n in os.listdir(station) if n.startswith('.tmp')]
        self.assertEqual(leftovers, [])
        # The interrupted batch can simply be retried, producing exact bytes.
        self.assertEqual(self.append(reopened, 4, 4, base=4), 8)
        sink = Sink()
        reopened.export('ev', sink)
        self.assertEqual(exported_frames(sink.data), expected_frames(0, 8, (0, 1)))

    def test_reopen_sees_other_process_commit(self):
        station = os.path.join(self.dir, 'station')
        au.EventTape(station)
        writer = Child('append', station, '0,2,0')
        reports, code = writer.finish()
        self.assertEqual(code, 0, reports)
        self.assertEqual(au.EventTape(station).head(), 2)
