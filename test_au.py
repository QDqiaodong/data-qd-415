from io import BytesIO
import unittest
from au import AudioError, Recording, UNKNOWN
from demo import fixture, main


class ShortReads(BytesIO):
    def read(self, n=-1):
        return super().read(min(n, 3) if n >= 0 else 3)


class AuTests(unittest.TestCase):
    def test_mulaw_and_partial_frame(self):
        main()

    def test_pcm_word_order_under_short_reads(self):
        self.assertEqual(list(Recording(ShortReads(fixture(b'\x01\x02\xff\xfe', 3))).frames()), [(258, -2)])
        self.assertEqual(list(Recording(ShortReads(fixture(b'\x80\x7f', 2, size=UNKNOWN))).frames()), [(-32768, 32512)])

    def test_header_and_declared_bounds(self):
        for raw in (fixture(b'\xff'), fixture(b'\xff\xff')[:-1], fixture(b'', encoding=4), fixture(b'') + b'!'):
            with self.assertRaises(AudioError):
                list(Recording(BytesIO(raw)).frames())
