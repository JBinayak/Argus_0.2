"""Checks for window coverage, time mapping and review-only observation labels."""
import json
import unittest

from qwen_label_who_pilot import OBSERVATION_LABELS, make_windows, map_segments, window_indices
from qwen_video_smoke_test import validate_response


class WindowTests(unittest.TestCase):
    def test_complete_clip_coverage_with_overlaps_and_short_final_window(self):
        windows = make_windows()
        self.assertEqual(windows, [(0, 10), (8, 18), (16, 26), (24, 34),
                                   (32, 42), (40, 50), (48, 58), (56, 66), (64, 71)])
        for before, after in zip(windows, windows[1:]):
            self.assertEqual(before[1] - after[0], 2)

    def test_frame_selection_is_half_open_and_retains_overlap(self):
        seconds = [0, 7.52, 8, 8.52, 9.52, 10]
        self.assertEqual(window_indices(seconds, 0, 10), [0, 1, 2, 3, 4])
        self.assertEqual(window_indices(seconds, 8, 18), [2, 3, 4, 5])

    def test_relative_times_map_to_clip_and_original_without_relabeling(self):
        segment = {'start_seconds': 1.5, 'end_seconds': 3, 'action': 'water_contact'}
        mapped = map_segments([segment], 64, 71)[0]
        self.assertEqual(mapped['clip_start_seconds'], 65.5)
        self.assertEqual(mapped['original_start_seconds'], 75.5)
        self.assertEqual(mapped['original_end_seconds'], 77)
        self.assertEqual(mapped['action'], 'water_contact')
        self.assertFalse(mapped['training_approved'])
        self.assertEqual(mapped['review_status'], 'pending')
        self.assertNotIn('clip_start_seconds', segment)

    def test_observation_labels_and_final_window_bounds(self):
        segment = {'start_seconds': 0, 'end_seconds': 7, 'action': 'water_contact',
                   'side': 'unknown', 'visibility': 'clear',
                   'evidence': 'Visible stream contacts a hand', 'uncertainty': ''}
        self.assertEqual(validate_response(json.dumps([segment]), duration=7,
                                          labels=OBSERVATION_LABELS)['segments'], [segment])
        for changes in [{'end_seconds': 8}, {'action': 'rinse_hands'}, {'action': 'wet_hands'}]:
            with self.assertRaises(ValueError):
                validate_response(json.dumps([{**segment, **changes}]), duration=7,
                                  labels=OBSERVATION_LABELS)
        with self.assertRaises(ValueError):
            validate_response(json.dumps([segment]))


if __name__ == '__main__':
    unittest.main()
