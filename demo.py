from io import BytesIO
import struct
from au import AudioError, Recording, UNKNOWN


def fixture(data, encoding=1, *, size=None):
    return struct.pack('>4s5I', b'.snd', 28, len(data) if size is None else size, encoding, 8000, 2) + b'lab\0' + data


def main():
    recording = Recording(BytesIO(fixture(b'\xff\x7f\x80\x00')))
    got = list(recording.frames())
    assert got == [(0, 0), (32124, -32124)] and recording.format.annotation == b'lab'
    print('AU stereo μ-law frames:', got)
    try:
        list(Recording(BytesIO(fixture(b'\xff\x00\x80', size=UNKNOWN))).frames())
    except AudioError as error:
        print('Partial stereo frame refused:', error)
    else:
        raise AssertionError('partial channel group accepted')


if __name__ == '__main__':
    main()
