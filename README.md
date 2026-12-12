# Sun AU acoustic recording intake

`Recording` reads Sun AU headers, annotations and interleaved frames from a blocking binary stream. Supported encodings are μ-law, signed 8-bit PCM and big-endian signed 16-bit PCM. Frames contain signed 16-bit-scale integers in original channel order. Both declared length and unknown length are supported. Exhaust `frames()` once to validate the tail. Each input is limited to 8 MiB of data.

## Protected publication and tile recovery

`publish_protected(source, audio_sink, repair_sink)` validates any supported
source once, then writes two artefacts:

* a canonical AU — big-endian signed 16-bit PCM, a fixed 24-byte header with an
  explicit data length, no annotation and no trailing bytes; the sample rate,
  channel order and every decoded sample are preserved;
* a repair package holding the release specification, a CRC32 per 4 KiB tile
  and two GF(2⁸) parity tiles per group of 16 tiles. The package is at most
  half the body size plus 128 KiB. Nothing is written to either sink unless the
  whole source passes validation; each sink receives its artefact in one
  complete `write(bytes)`.

`read_protected_tile(audio, repair, tile)` treats `repair` as the selected
release and `audio` as a same-specification copy whose body may contain altered
or missing bytes. Tiles are 4 KiB, numbered from zero, 16 tiles per group; the
final tile and final group may be shorter. A tile is bad when its CRC mismatches
or any of its bytes are missing. Up to two bad tiles in the requested tile's
group are reconstructed; it returns `(data, damaged)` where `damaged` is the
ascending tuple of global bad-tile numbers in that group. Three or more bad
tiles raise `AudioError('unrecoverable group')`. Out-of-range tile numbers,
header mismatches and invalid repair packages raise `AudioError`; underlying I/O
errors propagate unchanged. Calls are independent and reuse the same seekable
stream pair. From entry to return or error, the bytes actually returned by the
two streams' `read` calls total at most 80 KiB, repeated reads included.

Python 3.11 standard library. The synthetic stereo sample yields `(0,0)` and `(32124,-32124)`. A half stereo frame is rejected.

```sh
python3 -B -m unittest -v
python3 -B demo.py
```
