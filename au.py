"""Bounded streaming Sun AU decoder for signed PCM and G.711 μ-law."""

from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import json
import os
import struct
import tempfile
import zlib

UNKNOWN = 0xFFFFFFFF
MAX_BYTES = 8 << 20

BLOCK_SIZE = 1 << 12          # 4 KiB recovery tiles
GROUP_SIZE = 16               # tiles per parity group; two parity tiles per group
REPAIR_MAGIC = b'AUR1'
REPAIR_HEADER = 64
REPAIR_TAIL = 128 << 10       # repair size allowance beyond half the body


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


# ---------------------------------------------------------------------------
# GF(2**8) arithmetic, primitive polynomial x**8 + x**4 + x**3 + x**2 + 1
# ---------------------------------------------------------------------------

_gf_exp = [0] * 512
_gf_log = [0] * 256
_value = 1
for _i in range(255):
    _gf_exp[_i] = _value
    _gf_log[_value] = _i
    _value <<= 1
    if _value & 0x100:
        _value ^= 0x11D
for _i in range(255, 512):
    _gf_exp[_i] = _gf_exp[_i - 255]


def gf_mul(a, b):
    if a == 0 or b == 0:
        return 0
    return _gf_exp[_gf_log[a] + _gf_log[b]]


def gf_inv(a):
    return _gf_exp[255 - _gf_log[a]]


def _mul_table(factor):
    return bytes(gf_mul(factor, value) for value in range(256))


def _xor_blocks(blocks, length):
    acc = 0
    for block in blocks:
        acc ^= int.from_bytes(block.ljust(length, b'\0'), 'big')
    return acc.to_bytes(length, 'big')


def _parity(blocks, length):
    """Return (P, Q): P is the plain XOR, Q carries distinct GF(2**8) weights."""
    parity_p = _xor_blocks(blocks, length)
    acc = 0
    for index, block in enumerate(blocks):
        weighted = block.ljust(length, b'\0').translate(_mul_table(_gf_exp[index]))
        acc ^= int.from_bytes(weighted, 'big')
    parity_q = acc.to_bytes(length, 'big')
    return parity_p, parity_q


def _repair_header(rate, channels, body_len, block_count, parity_offset):
    header = struct.pack(
        '>4s6I',
        REPAIR_MAGIC, 1, rate, channels, body_len, block_count, parity_offset)
    if len(header) > REPAIR_HEADER:
        raise AudioError('repair header overflow')
    return header.ljust(REPAIR_HEADER, b'\0')


def _canonical_header(rate, channels, body_len):
    return struct.pack('>4s5I', b'.snd', 24, body_len, 3, rate, channels)


def _build_repair(rate, channels, body):
    block_count = (len(body) + BLOCK_SIZE - 1) // BLOCK_SIZE
    checksums = bytearray()
    parity = bytearray()
    for first in range(0, block_count, GROUP_SIZE):
        group = [body[off:off + BLOCK_SIZE]
                 for off in range(first * BLOCK_SIZE,
                                  min((first + GROUP_SIZE) * BLOCK_SIZE, len(body)),
                                  BLOCK_SIZE)]
        for block in group:
            checksums += struct.pack('>I', zlib.crc32(block) & 0xFFFFFFFF)
        parity_p, parity_q = _parity(group, BLOCK_SIZE)
        parity += parity_p + parity_q
    parity_offset = REPAIR_HEADER + block_count * 4
    return _repair_header(rate, channels, len(body), block_count, parity_offset) + bytes(checksums) + bytes(parity)


def publish_protected(source, audio_sink, repair_sink):
    """Validate *source* once, then emit a canonical AU plus a repair package."""
    recording = Recording(source)
    rate = recording.format.rate
    channels = recording.format.channels
    body = bytearray()
    for frame in recording.frames():
        body += struct.pack('>' + 'h' * channels, *frame)
        if len(body) > MAX_BYTES:
            raise AudioError('declared data exceeds budget or lacks frame alignment')
    audio = _canonical_header(rate, channels, len(body)) + bytes(body)
    repair = _build_repair(rate, channels, bytes(body))
    audio_sink.write(audio)
    repair_sink.write(repair)
    return None


def _read_exact(stream, size):
    data = bytearray()
    while len(data) < size:
        piece = stream.read(size - len(data))
        if not piece:
            break
        data.extend(piece)
    return bytes(data)


def _read_strict(stream, size, message='invalid repair package'):
    data = _read_exact(stream, size)
    if len(data) != size:
        raise AudioError(message)
    return data


def _read_repair_header(repair):
    raw = _read_strict(repair, REPAIR_HEADER)
    if len(raw) != REPAIR_HEADER:
        raise AudioError('invalid repair package')
    magic, version, rate, channels, body_len, block_count, parity_offset = struct.unpack('>4s6I', raw[:28])
    if (magic != REPAIR_MAGIC or version != 1
            or not 1 <= rate <= 384000 or not 1 <= channels <= 8
            or body_len > MAX_BYTES or body_len % (channels * 2)):
        raise AudioError('invalid repair package')
    expected_blocks = (body_len + BLOCK_SIZE - 1) // BLOCK_SIZE
    expected_offset = REPAIR_HEADER + expected_blocks * 4
    if block_count != expected_blocks or parity_offset != expected_offset:
        raise AudioError('invalid repair package')
    expected_size = expected_offset + ((block_count + GROUP_SIZE - 1) // GROUP_SIZE) * 2 * BLOCK_SIZE
    if repair.seek(0, 2) != expected_size:
        raise AudioError('invalid repair package')
    return rate, channels, body_len, block_count, expected_offset


def _read_group_crcs(repair, group, group_size):
    repair.seek(REPAIR_HEADER + group * GROUP_SIZE * 4)
    table_raw = _read_strict(repair, group_size * 4)
    return [struct.unpack('>I', table_raw[i:i + 4])[0]
            for i in range(0, group_size * 4, 4)]


def _read_group_parity(repair, parity_offset, group):
    repair.seek(parity_offset + group * 2 * BLOCK_SIZE)
    raw = _read_strict(repair, 2 * BLOCK_SIZE)
    return raw[:BLOCK_SIZE], raw[BLOCK_SIZE:]


def _recover(blocks, damaged, parity_p, parity_q):
    """Reconstruct the missing tile positions in *blocks* (local indices).

    *blocks* has GROUP_SIZE slots; unused slots of a short final group hold
    empty bytes and are treated as zero padding, matching publish parity.
    """
    missing = list(damaged)
    if len(missing) == 1:
        i = missing[0]
        known = [blocks[k] for k in range(GROUP_SIZE) if k not in damaged]
        blocks[i] = bytearray(_xor_blocks(known + [parity_p], BLOCK_SIZE))
        return
    i, j = missing
    diff_p = int.from_bytes(parity_p, 'big')
    diff_q = int.from_bytes(parity_q, 'big')
    for k in range(GROUP_SIZE):
        if k in damaged:
            continue
        padded = blocks[k].ljust(BLOCK_SIZE, b'\0')
        diff_p ^= int.from_bytes(padded, 'big')
        diff_q ^= int.from_bytes(padded.translate(_mul_table(_gf_exp[k])), 'big')
    # diff_p = X_i xor X_j ; diff_q = a_i*X_i xor a_j*X_j, a_k = alpha**k
    ai, aj = _gf_exp[i], _gf_exp[j]
    rhs = diff_q ^ int.from_bytes(
        diff_p.to_bytes(BLOCK_SIZE, 'big').translate(_mul_table(ai)), 'big')
    xj = rhs.to_bytes(BLOCK_SIZE, 'big').translate(_mul_table(gf_inv(ai ^ aj)))
    xi = (diff_p ^ int.from_bytes(xj, 'big')).to_bytes(BLOCK_SIZE, 'big')
    blocks[i] = bytearray(xi)
    blocks[j] = bytearray(xj)


def read_protected_tile(audio, repair, tile):
    if not isinstance(tile, int) or isinstance(tile, bool):
        raise AudioError('tile number out of range')
    repair.seek(0)
    rate, channels, body_len, block_count, parity_offset = _read_repair_header(repair)
    if tile < 0 or tile >= block_count:
        raise AudioError('tile number out of range')
    group = tile // GROUP_SIZE
    group_size = min(GROUP_SIZE, block_count - group * GROUP_SIZE)
    checksums = _read_group_crcs(repair, group, group_size)

    audio.seek(0)
    header = _read_exact(audio, 24)
    if len(header) != 24 or header != _canonical_header(rate, channels, body_len):
        raise AudioError('AU header does not match repair package')

    first = group * GROUP_SIZE
    damaged = []
    blocks = []
    for local in range(GROUP_SIZE):
        global_index = first + local
        if local >= group_size:
            blocks.append(b'')
            continue
        audio.seek(24 + global_index * BLOCK_SIZE)
        actual_len = min(BLOCK_SIZE, body_len - global_index * BLOCK_SIZE)
        chunk = _read_exact(audio, actual_len)
        if len(chunk) < actual_len or zlib.crc32(chunk) != checksums[local]:
            damaged.append(local)
        blocks.append(chunk)

    if len(damaged) >= 3:
        raise AudioError('unrecoverable group')
    if damaged:
        parity_p, parity_q = _read_group_parity(repair, parity_offset, group)
        _recover(blocks, damaged, parity_p, parity_q)
        for local in damaged:
            global_index = first + local
            actual_len = min(BLOCK_SIZE, body_len - global_index * BLOCK_SIZE)
            block = bytes(blocks[local])[:actual_len]
            blocks[local] = block
            if zlib.crc32(block) != checksums[local]:
                raise AudioError('invalid repair package')

    audio.seek(24 + body_len)
    if audio.read(1):
        raise AudioError('AU data after declared length or byte budget')

    requested = bytes(blocks[tile - first])
    return requested, tuple(first + local for local in damaged)


# ---------------------------------------------------------------------------
# Event tape: a rolling multi-process stereo station
# ---------------------------------------------------------------------------

_STATE = 'state.json'
_LOCK = 'lock'
_CHUNK = 'chunk-%d-%d.pcm'
_TMP = '.tmp-'
TAPE_RATE = 48000
TAPE_WINDOW = 4
TAPE_QUOTA = 32
TAPE_MAX_SECONDS = 86400
_SAMPLES = TAPE_RATE * 2          # bytes of one mono second of PCM16
_EVENT_CHANNELS = {(0,), (1,), (0, 1), (1, 0)}


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _valid_name(name):
    return (isinstance(name, str) and 1 <= len(name) <= 16
            and all('a' <= c <= 'z' for c in name))


def _required(head, events):
    """The set of (second, channel) pairs that must be retained."""
    needed = set()
    for second in range(max(0, head - TAPE_WINDOW), head):
        needed.add((second, 0))
        needed.add((second, 1))
    for event in events.values():
        for second in range(event['start'], min(event['end'], head)):
            for channel in event['channels']:
                needed.add((second, channel))
    return needed


class EventTape:
    """A rolling four-second stereo station that survives processes."""

    def __init__(self, path):
        self.path = os.fspath(path)
        try:
            os.makedirs(self.path, exist_ok=True)
        except OSError:
            raise AudioError('invalid')
        if not os.path.isdir(self.path):
            raise AudioError('invalid')
        self._lockfd = os.open(os.path.join(self.path, _LOCK),
                               os.O_RDWR | os.O_CREAT, 0o644)
        self._closed = False
        try:
            with self._locked():
                if os.path.exists(self._join(_STATE)):
                    self._load()
                    self._collect()
                else:
                    for entry in os.listdir(self.path):
                        if entry != _LOCK:
                            raise AudioError('invalid')
                    self._store({'version': 1, 'head': 0, 'events': {}})
        except Exception:
            self.close()
            raise

    # -- plumbing ---------------------------------------------------------

    def _join(self, name):
        return os.path.join(self.path, name)

    @contextmanager
    def _locked(self):
        fcntl.flock(self._lockfd, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(self._lockfd, fcntl.LOCK_UN)

    def _load(self):
        try:
            with open(self._join(_STATE), 'rb') as handle:
                state = json.loads(handle.read().decode('utf-8'))
        except (OSError, ValueError):
            raise AudioError('invalid')
        if (not isinstance(state, dict) or state.get('version') != 1
                or not _is_int(state.get('head')) or state['head'] < 0
                or not isinstance(state.get('events'), dict)):
            raise AudioError('invalid')
        events = {}
        for name, event in state['events'].items():
            if (not _valid_name(name) or not isinstance(event, dict)
                    or not _is_int(event.get('start')) or not _is_int(event.get('end'))
                    or not isinstance(event.get('channels'), list)):
                raise AudioError('invalid')
            channels = tuple(event['channels'])
            if (channels not in _EVENT_CHANNELS
                    or event['start'] < 0 or event['end'] < event['start']
                    or not 1 <= event['end'] - event['start'] <= 8):
                raise AudioError('invalid')
            events[name] = {'start': event['start'], 'end': event['end'],
                            'channels': channels}
        return {'version': 1, 'head': state['head'], 'events': events}

    def _store(self, state):
        payload = json.dumps({
            'version': 1, 'head': state['head'],
            'events': {name: {'start': e['start'], 'end': e['end'],
                              'channels': list(e['channels'])}
                       for name, e in state['events'].items()},
        }, separators=(',', ':')).encode('utf-8')
        temp = self._join(_TMP + 'state-%d-%d' % (os.getpid(), id(payload)))
        try:
            with open(temp, 'wb') as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp, self._join(_STATE))
        finally:
            try:
                os.unlink(temp)
            except OSError:
                pass

    def _collect(self, state=None):
        """Drop chunks that no window or event still needs."""
        if state is None:
            state = self._load()
        needed = _required(state['head'], state['events'])
        for entry in os.listdir(self.path):
            if entry.startswith(_TMP):
                try:
                    os.unlink(self._join(entry))
                except OSError:
                    pass
                continue
            if not entry.startswith('chunk-') or not entry.endswith('.pcm'):
                continue
            try:
                middle = entry[len('chunk-'):-len('.pcm')]
                second_text, channel_text = middle.split('-')
                key = (int(second_text), int(channel_text))
            except (ValueError, TypeError):
                continue
            if key not in needed:
                try:
                    os.unlink(self._join(entry))
                except OSError:
                    pass

    def close(self):
        if getattr(self, '_closed', True):
            return
        self._closed = True
        try:
            os.close(self._lockfd)
        except OSError:
            pass

    def __del__(self):
        self.close()

    # -- public operations -------------------------------------------------

    def head(self):
        with self._locked():
            return self._load()['head']

    def append(self, expected, source):
        if not _is_int(expected) or expected < 0:
            raise AudioError('invalid')
        seconds, left, right = self._decode(source)
        try:
            with self._locked():
                state = self._load()
                if state['head'] != expected:
                    raise AudioError('stale')
                new_head = state['head'] + seconds
                if new_head > TAPE_MAX_SECONDS:
                    raise AudioError('full')
                needed = _required(new_head, state['events'])
                if len(needed) > TAPE_QUOTA:
                    raise AudioError('full')
                written = []
                try:
                    self._commit(state['head'], seconds, left, right,
                                 needed, written)
                    state['head'] = new_head
                    self._store(state)
                except BaseException:
                    for second, channel in written:
                        try:
                            os.unlink(self._join(_CHUNK % (second, channel)))
                        except OSError:
                            pass
                    raise
                self._collect(state)
                return new_head
        finally:
            left.close()
            right.close()

    def _decode(self, source):
        """Validate one complete AU and spool its channels as PCM16.

        I/O failures propagate unchanged; every well-formedness problem is
        reported as AudioError('invalid').
        """
        left = tempfile.TemporaryFile()
        right = tempfile.TemporaryFile()
        try:
            try:
                recording = Recording(source)
                if (recording.format.rate != TAPE_RATE
                        or recording.format.channels != 2):
                    raise AudioError('invalid')
                limit = TAPE_WINDOW * TAPE_RATE
                pending_left = []
                pending_right = []

                def flush():
                    if pending_left:
                        left.write(struct.pack('>%dh' % len(pending_left), *pending_left))
                        right.write(struct.pack('>%dh' % len(pending_right), *pending_right))
                        pending_left.clear()
                        pending_right.clear()

                count = 0
                for frame in recording.frames():
                    pending_left.append(frame[0])
                    pending_right.append(frame[1])
                    count += 1
                    if count > limit:
                        raise AudioError('invalid')
                    if len(pending_left) >= 512:
                        flush()
                flush()
                if count == 0 or count % TAPE_RATE:
                    raise AudioError('invalid')
                seconds = count // TAPE_RATE
                if not 1 <= seconds <= TAPE_WINDOW:
                    raise AudioError('invalid')
                left.flush()
                right.flush()
                left.seek(0)
                right.seek(0)
                return seconds, left, right
            except OSError:
                raise
            except AudioError:
                raise AudioError('invalid') from None
            except Exception:
                raise AudioError('invalid') from None
        except BaseException:
            left.close()
            right.close()
            raise

    def _commit(self, first, seconds, left, right, needed, written):
        for index in range(seconds):
            second = first + index
            for channel, spool in ((0, left), (1, right)):
                data = spool.read(_SAMPLES)
                if len(data) != _SAMPLES:
                    raise AudioError('invalid')
                if (second, channel) not in needed:
                    continue
                self._write_chunk(second, channel, data)
                written.append((second, channel))

    def _write_chunk(self, second, channel, data):
        final = self._join(_CHUNK % (second, channel))
        temp = self._join(_TMP + 'chunk-%d-%d-%d' % (os.getpid(), second, channel))
        try:
            with open(temp, 'wb') as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp, final)
        finally:
            try:
                os.unlink(temp)
            except OSError:
                pass

    def mark(self, name, start, end, channels):
        if not _valid_name(name):
            raise AudioError('invalid')
        if not _is_int(start) or not _is_int(end) or start < 0 or end < start:
            raise AudioError('invalid')
        if not 1 <= end - start <= 8:
            raise AudioError('invalid')
        if not isinstance(channels, (tuple, list)):
            raise AudioError('invalid')
        try:
            normalized = tuple(channels)
        except TypeError:
            raise AudioError('invalid')
        if (len(normalized) not in (1, 2)
                or any(not _is_int(channel) for channel in normalized)
                or normalized not in _EVENT_CHANNELS):
            raise AudioError('invalid')
        with self._locked():
            state = self._load()
            if name in state['events'] or len(state['events']) >= 16:
                raise AudioError('invalid')
            if start >= state['head'] or start < state['head'] - TAPE_WINDOW:
                raise AudioError('invalid')
            state['events'][name] = {'start': start, 'end': end,
                                     'channels': normalized}
            self._store(state)
        return None

    def drop(self, name):
        with self._locked():
            state = self._load()
            if name not in state['events']:
                raise AudioError('missing')
            del state['events'][name]
            self._store(state)
            self._collect(state)
        return None

    def export(self, name, sink):
        body_len, spool, channels = self._snapshot(name)
        try:
            header = struct.pack('>4s5I', b'.snd', 24, body_len, 3,
                                 TAPE_RATE, channels)
            _deliver(sink, header)
            while True:
                piece = spool.read(1 << 16)
                if not piece:
                    break
                _deliver(sink, piece)
            return None
        finally:
            spool.close()

    def _snapshot(self, name):
        """Freeze one complete event body into an unlinked spool file."""
        spool = tempfile.TemporaryFile()
        try:
            with self._locked():
                state = self._load()
                event = state['events'].get(name)
                if event is None:
                    raise AudioError('missing')
                if event['end'] > state['head']:
                    raise AudioError('pending')
                start, end = event['start'], event['end']
                channels = event['channels']
                block = 512
                for second in range(start, end):
                    handles = {}
                    try:
                        for channel in channels:
                            handles[channel] = open(
                                self._join(_CHUNK % (second, channel)), 'rb')
                        remaining = TAPE_RATE
                        while remaining:
                            step = min(block, remaining)
                            parts = {}
                            for channel in channels:
                                raw = handles[channel].read(step * 2)
                                if len(raw) != step * 2:
                                    raise AudioError('missing')
                                parts[channel] = raw
                            out = bytearray(step * 2 * len(channels))
                            offset = 0
                            for index in range(step):
                                base = index * 2
                                for channel in channels:
                                    out[offset:offset + 2] = parts[channel][base:base + 2]
                                    offset += 2
                            spool.write(out)
                            remaining -= step
                    finally:
                        for handle in handles.values():
                            handle.close()
                body_len = (end - start) * TAPE_RATE * len(channels) * 2
            spool.seek(0)
            return body_len, spool, len(channels)
        except BaseException:
            spool.close()
            raise


def _deliver(sink, data):
    """Hand *data* to a blocking sink that reports consumed prefixes."""
    while data:
        taken = sink.write(data)
        if not _is_int(taken) or taken < 0 or taken > len(data):
            raise OSError('sink reported an invalid write length')
        if taken == 0:
            raise OSError('sink made no progress')
        data = data[taken:]
