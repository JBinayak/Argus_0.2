"""Decoder regression checks; run with Python, PyAV and Pillow installed."""
from fractions import Fraction
import json
from pathlib import Path
import tempfile
import unittest

import av

from qwen_video_smoke_test import decode_sampled_frames, validate_response
from qwen_water_contact_check import validate_contact


class ContactResponseTests(unittest.TestCase):
    def test_valid_contact_categories(self):
        for contact in ('yes', 'no', 'unclear'):
            row = {'hands_visibility': 'partial', 'water_contact': contact,
                   'evidence': 'Visible evidence description'}
            self.assertEqual(validate_contact(json.dumps(row)), row)

    def test_malformed_or_unstructured_answers_are_not_accepted(self):
        for row in [[], {}, {'water_contact': 'sometimes'},
                    {'water_contact': 'yes', 'hands_visibility': 'clear', 'evidence': ''}]:
            with self.subTest(row=row):
                with self.assertRaises(ValueError):
                    validate_contact(json.dumps(row))


class ResponseTests(unittest.TestCase):
    def setUp(self):
        self.segment = {'start_seconds': 0, 'end_seconds': 2,
                        'action': 'wet_hands', 'side': 'both', 'visibility': 'clear',
                        'evidence': 'Hands in visible water', 'uncertainty': ''}

    def test_array_is_normalized_without_changing_annotations(self):
        segments = [self.segment]
        for text in [json.dumps(segments), '```json\n' + json.dumps(segments) + '\n```']:
            self.assertEqual(validate_response(text), {'segments': segments})

    def test_object_is_preserved(self):
        data = {'segments': [self.segment]}
        self.assertEqual(validate_response(json.dumps(data)), data)

    def test_array_normalization_still_rejects_bad_annotations(self):
        cases = [[], [None], [{**self.segment, 'end_seconds': 17}],
                 [{**self.segment, 'start_seconds': float('nan')}],
                 [{**self.segment, 'action': 'invented'}],
                 [self.segment, self.segment]]
        for data in cases:
            with self.subTest(data=data):
                with self.assertRaises(ValueError):
                    validate_response(json.dumps(data))


class DecoderTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.video = Path(self.directory.name) / 'fixture.mp4'
        with av.open(str(self.video), mode='w') as container:
            stream = container.add_stream('mpeg4', rate=10)
            stream.width = stream.height = 64
            stream.pix_fmt = 'yuv420p'
            for index in range(20):
                frame = av.VideoFrame(64, 64, 'rgb24')
                frame.planes[0].update(bytes([index, 0, 0]) * (64 * 64))
                # Nonzero source timestamps must still map to excerpt time zero.
                frame.pts = 30 + index
                frame.time_base = Fraction(1, 10)
                for packet in stream.encode(frame):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)

    def test_native_timestamps_and_bounded_sampling(self):
        frames, metadata, seconds = decode_sampled_frames(self.video, duration=2, sample_fps=2)
        self.assertEqual(len(frames), 4)
        self.assertEqual(frames[0].size, (64, 64))
        self.assertEqual(metadata['frames_indices'], [0, 5, 10, 15])
        self.assertEqual(metadata['fps'], 10)
        for index, elapsed in zip(metadata['frames_indices'], seconds):
            self.assertAlmostEqual(elapsed, index / metadata['fps'])
        self.assertEqual(seconds, [0.0, 0.5, 1.0, 1.5])

    def test_short_video_fails_instead_of_padding_missing_footage(self):
        with self.assertRaisesRegex(ValueError, 'Video too short'):
            decode_sampled_frames(self.video, duration=4, sample_fps=2)

    def test_invalid_sampling_request(self):
        for duration, fps in [(0, 2), (2, float('nan')), (1.5, 2)]:
            with self.subTest(duration=duration, fps=fps):
                with self.assertRaises(ValueError):
                    decode_sampled_frames(self.video, duration=duration, sample_fps=fps)


if __name__ == '__main__':
    unittest.main()
