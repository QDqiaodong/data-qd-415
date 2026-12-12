"""End-to-end acceptance walkthrough for protected AU publication/recovery."""

import io
import struct

import au
from au import BLOCK_SIZE, GROUP_SIZE


class ShortReads(io.BytesIO):
    def read(self, n=-1):
        cap = 5
        return super().read(cap if n is None or n < 0 else min(n, cap))


class Meter(io.BytesIO):
    def __init__(self, data):
        super().__init__(data)
        self.read_bytes = 0

    def read(self, n=-1):
        cap = 257
        piece = super().read(cap if n is None or n < 0 else min(n, cap))
        self.read_bytes += len(piece)
        return piece


class Sink:
    def __init__(self):
        self.buf = bytearray()

    def write(self, data):
        self.buf += data
        return len(data)


def main():
    channels, rate = 3, 48000
    frame_count = (au.MAX_BYTES - 1234) // (channels * 2)
    frames = [
        tuple((i * 4099 + c * 51001) % 65536 - 32768 for c in range(channels))
        for i in range(frame_count)
    ]
    body = b''.join(struct.pack('>3h', *f) for f in frames)

    # --- 1. publish from a short-read source close to 8 MiB ------------------
    header = struct.pack('>4s5I', b'.snd', 30, len(body), 3, rate, channels)
    source = ShortReads(header + b'note\0\0' + body)
    audio_sink, repair_sink = Sink(), Sink()
    assert au.publish_protected(source, audio_sink, repair_sink) is None
    audio, repair = bytes(audio_sink.buf), bytes(repair_sink.buf)

    assert audio[:24] == struct.pack('>4s5I', b'.snd', 24, len(body), 3, rate, channels)
    assert audio[24:] == body and len(audio) == 24 + len(body)
    assert list(au.Recording(io.BytesIO(audio)).frames()) == frames
    assert len(repair) <= len(body) // 2 + au.REPAIR_TAIL
    print(f'1. published {len(body)} byte body; repair {len(repair)} bytes, '
          f'limit {len(body)//2 + au.REPAIR_TAIL}; samples preserved')

    block_count = (len(body) + BLOCK_SIZE - 1) // BLOCK_SIZE
    group = 4
    first = group * GROUP_SIZE

    # --- 2. two full tiles altered, header/length kept -----------------------
    copy = bytearray(audio)
    for local in (2, 11):
        off = 24 + (first + local) * BLOCK_SIZE
        copy[off] ^= 0x5A
        copy[off + 999] ^= 0xA5
    tile = first + 11
    a, r = Meter(bytes(copy)), Meter(repair)
    data, damaged = au.read_protected_tile(a, r, tile)
    assert data == body[tile * BLOCK_SIZE:(tile + 1) * BLOCK_SIZE]
    assert damaged == (first + 2, first + 11)
    used = a.read_bytes + r.read_bytes
    assert used <= 80 << 10
    print(f'2. recovered tile {tile}; damaged={damaged}; read {used} bytes '
          f'({used/1024:.1f} KiB <= 80 KiB)')

    # --- 3. second legal release, identical header, different group bytes ----
    other = bytearray(body)
    other[(first + 7) * BLOCK_SIZE + 1] ^= 0x33
    h2 = struct.pack('>4s5I', b'.snd', 30, len(other), 3, rate, channels)
    s2 = ShortReads(h2 + b'note\0\0' + bytes(other))
    a2s, r2s = Sink(), Sink()
    au.publish_protected(s2, a2s, r2s)
    assert a2s.buf[:24] == audio[:24]  # headers indistinguishable
    try:
        au.read_protected_tile(Meter(bytes(copy)), Meter(bytes(r2s.buf)), tile)
    except au.AudioError as error:
        assert str(error) == 'unrecoverable group'
        print(f'3. second release with another differing tile rejected: {error}')
    else:
        raise AssertionError('cross-release recovery was wrongly accepted')

    # --- 4. last tile missing its tail, neighbour altered --------------------
    last_tile = block_count - 1
    last_len = min(BLOCK_SIZE, len(body) - last_tile * BLOCK_SIZE)
    neighbour = last_tile - 1
    copy4 = bytearray(audio)
    copy4[24 + neighbour * BLOCK_SIZE + 7] ^= 0x0C
    copy4 = copy4[:-411]  # drop tail bytes belonging to the final tile
    a, r = Meter(bytes(copy4)), Meter(repair)
    data, damaged = au.read_protected_tile(a, r, last_tile)
    assert len(data) == last_len
    assert data == body[last_tile * BLOCK_SIZE:last_tile * BLOCK_SIZE + last_len]
    assert damaged == tuple(sorted((neighbour, last_tile)))
    print(f'4. truncated last tile restored to {last_len} bytes; '
          f'damaged={damaged}')

    # --- 5. three bad tiles in one group, then healthy group, same streams ---
    copy5 = bytearray(audio)
    for local in (0, 5, 13):
        copy5[24 + (first + local) * BLOCK_SIZE + 2] ^= 0xFF
    a, r = Meter(bytes(copy5)), Meter(repair)
    try:
        au.read_protected_tile(a, r, first)
    except au.AudioError as error:
        assert str(error) == 'unrecoverable group'
        print(f'5a. three-bad group rejected on shared streams: {error}')
    healthy = first + GROUP_SIZE + 4
    data, damaged = au.read_protected_tile(a, r, healthy)
    assert data == body[healthy * BLOCK_SIZE:(healthy + 1) * BLOCK_SIZE]
    assert damaged == ()
    print(f'5b. healthy tile {healthy} still recovered on same streams; '
          f'damaged={damaged}')

    print('ALL ACCEPTANCE SCENARIOS PASSED')


if __name__ == '__main__':
    main()
