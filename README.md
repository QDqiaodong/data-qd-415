# Sun AU acoustic recording intake

`Recording` reads Sun AU headers, annotations and interleaved frames from a blocking binary stream. Supported encodings are μ-law, signed 8-bit PCM and big-endian signed 16-bit PCM. Frames contain signed 16-bit-scale integers in original channel order. Both declared length and unknown length are supported. Exhaust `frames()` once to validate the tail. Each input is limited to 8 MiB of data.

Python 3.11 standard library. The synthetic stereo sample yields `(0,0)` and `(32124,-32124)`. A half stereo frame is rejected.

```sh
python3 -B -m unittest -v
python3 -B demo.py
```
