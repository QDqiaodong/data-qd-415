"""End-to-end acceptance walkthrough for au.EventTape.

Run with:  python3 -B acceptance_tape.py
"""

import io
import os
import struct
import subprocess
import sys
import tempfile
import time

import au

RATE = 48000
CHILD = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tapechild.py')


def pcm_second(index):
    out = bytearray()
    for k in range(RATE):
        left = ((index * 100003 + k * 7) % 65536) - 32768
        right = ((index * 100003 + k * 7 + 1) % 65536) - 32768
        out += struct.pack('>hh', left, right)
    return bytes(out)


def stereo_au(seconds, base):
    body = b''.join(pcm_second(base + offset) for offset in range(seconds))
    return struct.pack('>4s5I', b'.snd', 24, len(body), 3, RATE, 2) + body


class ShortReads(io.BytesIO):
    def read(self, n=-1):
        return super().read(min(n, 4096) if n is None or n < 0 else min(n, 4096))


class Sink:
    def __init__(self):
        self.buf = bytearray()

    def write(self, data):
        self.buf += bytes(data)
        return len(data)


class PausingSink:
    def __init__(self, pause_after):
        self.buf = bytearray()
        self.calls = 0
        self.pause_after = pause_after

    def write(self, data):
        if self.calls >= self.pause_after:
            raise OSError('paused')
        self.calls += 1
        self.buf += bytes(data[:1])
        return 1


def frames_of(data):
    return list(au.Recording(io.BytesIO(data)).frames())


def wanted(start, end, channels):
    out = []
    for second in range(start, end):
        for k in range(RATE):
            left = ((second * 100003 + k * 7) % 65536) - 32768
            right = ((second * 100003 + k * 7 + 1) % 65536) - 32768
            out.append(tuple((left, right)[c] for c in channels))
    return out


def usage(path):
    return sum(os.path.getsize(os.path.join(path, name))
               for name in os.listdir(path)
               if os.path.isfile(os.path.join(path, name)))


def append(tape, expected, seconds=1, base=None):
    start = expected if base is None else base
    return tape.append(expected, ShortReads(stereo_au(seconds, start)))


def main():
    with tempfile.TemporaryDirectory() as root:
        station = os.path.join(root, 'station')
        tape = au.EventTape(station)
        assert tape.head() == 0

        # --- 1. rolling intake, cross-batch event, capacity ------------------
        assert append(tape, 0, 4) == 4
        tape.mark('first', 0, 8, (0, 1))
        assert append(tape, 4, 4) == 8
        tape.mark('second', 7, 13, (0, 1))
        for second in range(8, 13):
            assert append(tape, second, 1, base=second) == second + 1
        try:
            append(tape, 13, 4, base=13)
        except au.AudioError as error:
            assert str(error) == 'full'
        else:
            raise AssertionError('over-capacity batch accepted')
        assert tape.head() == 13
        print('1. [0,8) and [7,13) registered; four seconds at 13 correctly full')

        shifted_station = os.path.join(root, 'shifted')
        shifted = au.EventTape(shifted_station)
        assert append(shifted, 0, 4) == 4
        shifted.mark('first', 1, 9, (0, 1))
        assert append(shifted, 4, 4) == 8
        shifted.mark('second', 7, 13, (0, 1))
        for second in range(8, 13):
            assert append(shifted, second, 1, base=second) == second + 1
        assert append(shifted, 13, 4, base=13) == 17
        print('2. starting the first event at second 1 makes the same batch fit')

        # --- 3. export paused, cancelled, name reused, window rolled --------
        slow = PausingSink(pause_after=1)
        try:
            tape.export('first', slow)
        except OSError:
            pass
        parked = bytes(slow.buf)
        assert len(parked) == 1
        assert usage(station) <= 6 << 20
        tape.drop('first')
        tape.mark('first', 11, 13, (0, 1))
        assert append(tape, 13, 4, base=13) == 17
        assert usage(station) <= 6 << 20
        fresh = Sink()
        tape.export('first', fresh)
        assert frames_of(bytes(fresh.buf)) == wanted(11, 13, (0, 1))
        assert bytes(fresh.buf)[:24] == struct.pack('>4s5I', b'.snd', 24, 2 * RATE * 4, 3, RATE, 2)
        print(f'3. cancelled/reused event exported {len(fresh.buf)} bytes; '
              f'directory {usage(station)} B <= 6 MiB')

        # The original event still exports its own bytes independently.
        sink = Sink()
        tape.export('second', sink)
        assert frames_of(bytes(sink.buf)) == wanted(7, 13, (0, 1))
        print('4. cross-batch event still exports [7,13) after rollover')

    # --- 5. two writers race: the late one is stale ------------------------
    with tempfile.TemporaryDirectory() as root:
        station = os.path.join(root, 'station')
        au.EventTape(station)
        gate = os.path.join(root, 'gate')
        environment = dict(os.environ, TAPE_GATE=gate)
        blocked = subprocess.Popen(
            [sys.executable, '-B', CHILD, 'append_blocking', station, '0,1,0,50000'],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=environment, text=True)
        assert blocked.stdout.readline().strip()
        winner = subprocess.run(
            [sys.executable, '-B', CHILD, 'append', station, '0,1,0'],
            capture_output=True, text=True)
        assert winner.returncode == 0, winner.stderr
        with open(gate + '.go', 'wb') as handle:
            handle.write(b'1')
        loser_out, loser_err = blocked.communicate(timeout=20)
        assert blocked.returncode != 0 and 'stale' in loser_err
        assert au.EventTape(station).head() == 1
        print('5. earliest writer won; blocked writer reported stale')

    # --- 6. kill a paused writer, reopen, verify, continue -----------------
    with tempfile.TemporaryDirectory() as root:
        station = os.path.join(root, 'station')
        tape = au.EventTape(station)
        for second in range(4):
            append(tape, second)
        tape.mark('kept', 1, 5, (0, 1))
        tape.close()
        gate = os.path.join(root, 'gate')
        environment = dict(os.environ, TAPE_GATE=gate)
        victim = subprocess.Popen(
            [sys.executable, '-B', CHILD, 'append_blocking', station, '4,1,4,90000'],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=environment, text=True)
        assert victim.stdout.readline().strip()
        victim.kill()
        victim.communicate()
        reopened = au.EventTape(station)
        assert reopened.head() == 4
        try:
            reopened.export('kept', Sink())
        except au.AudioError as error:
            assert str(error) == 'pending'
        else:
            raise AssertionError('incomplete event exported')
        assert append(reopened, 4, 1, base=4) == 5
        sink = Sink()
        reopened.export('kept', sink)
        assert frames_of(bytes(sink.buf)) == wanted(1, 5, (0, 1))
        print('6. killed writer left head=4; confirmed event intact, later append resumed')

    print('ALL EVENT-TAPE ACCEPTANCE SCENARIOS PASSED')


if __name__ == '__main__':
    main()
