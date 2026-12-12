"""Helper process bodies for multi-process EventTape tests.

Invoked as:  python3 -B tapechild.py <command> <station> <argument-file-or-value>

Everything is length-prefixed JSON on stdout so the parent can observe exactly
where a child got stuck.  The child never imports anything from the test
suite's directory beyond this file.
"""

import io
import json
import os
import struct
import sys
import time

import au


def pcm_second(index):
    out = bytearray()
    for k in range(48000):
        left = ((index * 100003 + k * 7) % 65536) - 32768
        right = ((index * 100003 + k * 7 + 1) % 65536) - 32768
        out += struct.pack('>hh', left, right)
    return bytes(out)


def stereo_au(seconds, base):
    body = b''.join(pcm_second(base + offset) for offset in range(seconds))
    return struct.pack('>4s5I', b'.snd', 24, len(body), 3, 48000, 2) + body


class BlockingSource:
    """A source whose read() blocks at a chosen byte offset."""

    def __init__(self, data, pause_at, gate):
        self.data = data
        self.pos = 0
        self.pause_at = pause_at
        self.gate = gate
        self.engaged = False

    def read(self, n=-1):
        if n is None or n < 0:
            n = len(self.data) - self.pos
        if not self.engaged and self.pos + n > self.pause_at:
            self.engaged = True
            emit({'event': 'paused', 'at': self.pos})
            self.gate.write(b'1')
            self.gate.flush()
            while not os.path.exists(self.gate.name + '.go'):
                time.sleep(0.01)
        piece = self.data[self.pos:self.pos + n]
        self.pos += len(piece)
        return piece


class BlockingSink:
    def __init__(self, gate, pause_after):
        self.gate = gate
        self.pause_after = pause_after
        self.count = 0
        self.total = 0

    def write(self, data):
        if self.count == self.pause_after:
            emit({'event': 'writing', 'bytes': self.total})
            self.gate.write(b'1')
            self.gate.flush()
            while not os.path.exists(self.gate.name + '.go'):
                time.sleep(0.01)
        self.count += 1
        take = min(4096, len(data))
        self.total += take
        return take


def emit(payload):
    sys.stdout.write(json.dumps(payload) + '\n')
    sys.stdout.flush()



def _resume_wait(gate):
    while not os.path.exists(gate.name + '.go'):
        time.sleep(0.01)


class GatedSink:
    """Blocks at a chosen call, then delivers the *same* snapshot to the end."""

    def __init__(self, gate, pause_after, record_path):
        self.gate = gate
        self.pause_after = pause_after
        self.count = 0
        self.total = 0
        self.record_path = record_path
        self.record = open(record_path, 'wb')

    def write(self, data):
        if self.count == self.pause_after:
            emit({'event': 'writing', 'bytes': self.total})
            self.gate.write(b'1')
            self.gate.flush()
            _resume_wait(self.gate)
        self.count += 1
        take = min(4096, len(data))
        self.record.write(bytes(data[:take]))
        self.record.flush()
        self.total += take
        return take

def main():
    command, station, argument = sys.argv[1:4]
    tape = au.EventTape(station)
    delay = os.environ.get('TAPE_COMMIT_DELAY')
    if delay:
        original = au.EventTape._write_chunk
        state = {'n': 0}

        def slow(self, second, channel, data):
            state['n'] += 1
            if state['n'] == int(delay):
                emit({'event': 'commit', 'second': second, 'channel': channel})
                time.sleep(30)
            return original(self, second, channel, data)

        au.EventTape._write_chunk = slow
    if command == 'append':
        expected, seconds, base = (int(x) for x in argument.split(','))
        result = tape.append(expected, io.BytesIO(stereo_au(seconds, base)))
        emit({'event': 'done', 'head': result})
    elif command == 'append_blocking':
        expected, seconds, base, pause_at = (int(x) for x in argument.split(','))
        gate = open(os.environ['TAPE_GATE'], 'wb')
        source = BlockingSource(stereo_au(seconds, base), pause_at, gate)
        result = tape.append(expected, source)
        emit({'event': 'done', 'head': result})
    elif command == 'export_blocking':
        name, pause_after = argument.split(',')
        gate = open(os.environ['TAPE_GATE'], 'wb')
        tape.export(name, BlockingSink(gate, int(pause_after)))
        emit({'event': 'done'})
    elif command == 'export_gated':
        name, pause_after, record_path = argument.split(',')
        gate = open(os.environ['TAPE_GATE'], 'wb')
        sink = GatedSink(gate, int(pause_after), record_path)
        tape.export(name, sink)
        sink.record.close()
        emit({'event': 'done', 'bytes': sink.total})
    elif command == 'mark':
        name, start, end, channels = argument.split(',')
        tape.mark(name, int(start), int(end),
                  tuple(int(c) for c in channels))
        emit({'event': 'done'})
    elif command == 'drop':
        tape.drop(argument)
        emit({'event': 'done'})
    elif command == 'head':
        emit({'event': 'done', 'head': tape.head()})
    else:
        raise SystemExit('unknown command ' + command)


if __name__ == '__main__':
    main()
