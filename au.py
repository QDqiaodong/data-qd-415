"""Bounded streaming Sun AU decoder for signed PCM and G.711 μ-law."""

from dataclasses import dataclass
import struct

UNKNOWN = 0xFFFFFFFF
MAX_BYTES = 8 << 20


class AudioError(ValueError):
    pass


def collect(source, size):
    data = bytearray()
    while len(data) < size:
        piece = source.read(size - len(data))
        if not piece:
            break
        data.extend(piece)
    return bytes(data)


def exact(source, size):
    data = collect(source, size)
    if len(data) != size:
        raise AudioError('truncated AU data')
    return data


def mulaw(value):
    value ^= 0xFF
    magnitude = (((value & 15) * 8 + 132) << ((value >> 4) & 7)) - 132
    return -magnitude if value & 128 else magnitude


@dataclass(frozen=True)
class Format:
    rate: int
    channels: int
    encoding: int
    annotation: bytes


class Recording:
    def __init__(self, source):
        self.source = source
        magic, start, self.size, encoding, rate, channels = struct.unpack('>4s5I', exact(source, 24))
        if magic != b'.snd' or not 24 <= start <= 65536 or not 1 <= channels <= 8 or not 1 <= rate <= 384000:
            raise AudioError('invalid AU header')
        if encoding not in (1, 2, 3):
            raise AudioError('unsupported AU encoding')
        self.stride = channels * (2 if encoding == 3 else 1)
        if self.size != UNKNOWN and (self.size > MAX_BYTES or self.size % self.stride):
            raise AudioError('declared data exceeds budget or lacks frame alignment')
        self.format = Format(rate, channels, encoding, exact(source, start - 24).rstrip(b'\0'))
        self.started = False

    def frames(self):
        if self.started:
            raise AudioError('recording can only be consumed once')
        self.started = True
        remaining = MAX_BYTES if self.size == UNKNOWN else self.size
        while remaining >= self.stride:
            wanted = min(remaining // self.stride, 256) * self.stride
            raw = collect(self.source, wanted)
            end = len(raw) - len(raw) % self.stride
            for offset in range(0, end, self.stride):
                frame = raw[offset:offset + self.stride]
                if self.format.encoding == 3:
                    yield struct.unpack('>' + 'h' * self.format.channels, frame)
                elif self.format.encoding == 2:
                    yield tuple(sample << 8 for sample in struct.unpack('b' * self.format.channels, frame))
                else:
                    yield tuple(map(mulaw, frame))
            if len(raw) < wanted:
                if self.size != UNKNOWN or end != len(raw):
                    raise AudioError('truncated or partial AU frame')
                return
            remaining -= len(raw)
        if self.source.read(1):
            raise AudioError('AU data after declared length or byte budget')
