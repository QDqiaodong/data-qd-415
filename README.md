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

## Event tape: a rolling multi-process station

`au.EventTape(path)` opens (or creates) a station in an empty directory and
reopens an existing one. The station is fixed at 48 000 Hz stereo; whole
seconds are numbered from zero and every span is half-open `[start, end)`.
`head()` reports how many seconds have been accepted.

`append(expected, source)` validates one complete 1–4 second stereo AU from a
short-reading blocking stream using `Recording`'s three encodings, annotations,
known/unknown length, sample and integrity rules, then commits it only if
`head()` still equals `expected`. A successful call returns the new head. A
stale expectation raises `AudioError('stale')`; bad format, specification or
duration raises `AudioError('invalid')` *before* staleness is considered; a
capacity overflow raises `AudioError('full')` after those checks. A failed
append never leaves a prefix.

`mark(name, start, end, channels)` records an event. `start` must lie in the
live four-second window and already have audio; `end` may be in the future; the
span is 1–8 seconds. `channels` is one of `(0,)`, `(1,)`, `(0,1)`, `(1,0)`. Names
are 1–16 lowercase letters; at most 16 events exist at once. Duplicate or
malformed arguments raise `AudioError('invalid')`. `drop(name)` removes a
pending or complete event and frees its storage immediately; both operations
return `None`.

The station keeps the latest four seconds of both channels plus every arrived
mono channel an event needs, sharing overlapping seconds and never reserving
future time. If a batch would push this live set past 32 mono-seconds it raises
`AudioError('full')` without advancing or discarding anything.

`export(name, sink)` refuses an incomplete event with `AudioError('pending')`
and an unknown one with `AudioError('missing')`, writing nothing. It delivers a
canonical AU — 24-byte header, explicit length, big-endian signed 16-bit PCM,
no annotation — with channels in the registered order. It returns `None` once
the whole body is accepted. `sink.write` may consume a prefix and report it;
zero progress or an invalid length raises `OSError`, and underlying I/O errors
propagate unchanged. A snapshot is frozen before the first byte is written, so
cancelling, recreating the same name and rolling the window cannot alter an
export already in flight, and export never deletes the event.

Multiple processes may open the same directory; each mutation is committed
atomically under an advisory lock and remains visible and durable after a
SIGKILL. A stalled reader or writer does not block others beyond a normal
mutation. At most one export and two writers cooperate, and the station never
exceeds one day of seconds. Appending or exporting leaves a tracemalloc heap
peak of at most 512 KiB over its starting point, and the directory's regular
files stay at or below 6 MiB after every mutation, including while an export is
paused.

```sh
python3 -B -m unittest -v
python3 -B demo.py
python3 -B acceptance_tape.py
```

