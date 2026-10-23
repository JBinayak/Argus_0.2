"""Analytic examples for overlap accounting, phase mapping and invalid inputs."""
import copy
import unittest

from evaluate_who_qwen import evaluate


def inputs(labels, windows):
    metadata = {'clip_sha256': 'test-clip', 'duration_seconds': 4,
                'original_seconds_offset': 10}
    reference = {**metadata, 'annotation_id': 'test-reference', 'segments': [
        {'id': f'r-{i}', 'clip_start_seconds': start, 'clip_end_seconds': end,
         'proposed_action': action} for i, (start, end, action) in enumerate(labels)]}
    proposals = {**metadata, 'annotation_id': 'test-model', 'model_run': 'test', 'windows': [
        {'window_id': i, 'start_seconds': start, 'end_seconds': end,
         'segments': [{'start_seconds': a, 'end_seconds': b, 'action': action}
                      for a, b, action in segments]}
        for i, (start, end, segments) in enumerate(windows, 1)]}
    return reference, proposals


class EvaluationTests(unittest.TestCase):
    def test_conflicting_windows_are_not_voted_or_counted_twice(self):
        ref, model = inputs([(0, 4, 'rub_palms')], [
            (0, 4, [(0, 4, 'rub_palms')]),
            (1, 3, [(1, 3, 'idle')])])
        report = evaluate(ref, model)
        self.assertEqual(report['coverage']['covered_seconds'], 4)
        self.assertEqual(report['coverage']['window_duration_sum_seconds'], 6)
        self.assertEqual(report['coverage']['unanimous_match'], 2)
        self.assertEqual(report['coverage']['conflict_match_available'], 2)
        self.assertEqual(report['weighted_confusion_seconds']['rub_palms'],
                         {'rub_palms': 3, 'idle': 1})

    def test_identical_duplicate_windows_leave_unique_time_metrics_unchanged(self):
        ref, model = inputs([(0, 4, 'rub_palms')], [(0, 4, [(0, 4, 'rub_palms')])])
        before = evaluate(ref, model)
        duplicate = copy.deepcopy(model['windows'][0])
        duplicate['window_id'] = 2
        model['windows'].append(duplicate)
        after = evaluate(ref, model)
        for key in ('weighted_confusion_seconds', 'per_reference_action', 'model_label_union_seconds'):
            self.assertEqual(before[key], after[key])
        self.assertEqual(after['coverage']['unanimous_match'], 4)
        self.assertEqual(after['coverage']['window_duration_sum_seconds'], 8)

    def test_water_mapping_does_not_create_phase_predictions(self):
        ref, model = inputs([(0, 2, 'wet_hands'), (2, 4, 'rinse_hands')],
                            [(0, 4, [(0, 4, 'water_contact')])])
        report = evaluate(ref, model)
        self.assertEqual(report['coverage']['unanimous_match'], 4)
        self.assertEqual(report['model_label_union_seconds'], {'water_contact': 4})
        self.assertEqual(report['boundary_diagnostics'][0]['model_comparison_action'], 'water_contact')
        self.assertEqual(report['boundary_diagnostics'][1]['overlapping_candidate']['start_delta_seconds'], -2)

    def test_hidden_credit_and_abstention_are_unions_not_window_sums(self):
        ref, model = inputs([(0, 4, 'insufficient_visibility')], [
            (0, 4, [(0, 2, 'dry_hands'), (2, 4, 'transition')]),
            (0, 4, [(0, 2, 'dry_hands'), (2, 4, 'insufficient_visibility')])])
        report = evaluate(ref, model)
        self.assertEqual(report['hidden_hands']['totals'],
                         {'reference_seconds': 4, 'any_action_credit_seconds': 2,
                          'any_abstention_seconds': 2})
        self.assertEqual(report['coverage']['unanimous_mismatch'], 2)
        self.assertEqual(report['coverage']['conflict_match_available'], 2)

    def test_missing_prediction_coverage_is_explicit(self):
        ref, model = inputs([(0, 4, 'rub_thumb')], [(1, 3, [(1, 3, 'rub_palms')])])
        report = evaluate(ref, model)
        self.assertEqual(report['coverage']['uncovered'], 2)
        self.assertEqual(report['coverage']['unanimous_mismatch'], 2)
        self.assertEqual(report['technique_core_check']['compared_seconds'], 3)
        self.assertEqual(report['technique_core_check']['any_matching_prediction_seconds'], 0)

    def test_half_open_boundaries_and_touching_support_components(self):
        ref, model = inputs([(0, 2, 'apply_soap'), (2, 4, 'rub_palms')],
                            [(0, 2, [(0, 2, 'apply_soap')]),
                             (2, 4, [(2, 4, 'rub_palms')])])
        report = evaluate(ref, model)
        self.assertEqual(report['coverage']['unanimous_match'], 4)
        self.assertEqual(report['coverage']['overlap_seconds'], 0)
        self.assertEqual(len(report['interval_comparison']), 2)

    def test_identity_and_partition_errors_are_rejected(self):
        ref, model = inputs([(0, 4, 'rub_palms')], [(0, 4, [(0, 4, 'rub_palms')])])
        for key, value in [('clip_sha256', 'wrong'), ('duration_seconds', 5),
                           ('original_seconds_offset', 0)]:
            changed = copy.deepcopy(model)
            changed[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                evaluate(ref, changed)
        changed = copy.deepcopy(model)
        changed['windows'][0]['segments'][0]['end_seconds'] = 3
        with self.assertRaises(ValueError):
            evaluate(ref, changed)
        changed_ref = copy.deepcopy(ref)
        changed_ref['segments'][0]['clip_start_seconds'] = 1
        with self.assertRaises(ValueError):
            evaluate(changed_ref, model)

    def test_optional_proposal_gaps_are_exposed_without_changing_reference(self):
        ref, model = inputs([(0, 4, 'rub_palms')], [(0, 4, [(1, 3, 'rub_palms')])])
        report = evaluate(ref, model, allow_prediction_gaps=True)
        self.assertEqual(report['coverage']['uncovered'], 2)
        self.assertEqual(report['coverage']['window_gap_seconds'], 2)
        self.assertEqual(report['weighted_confusion_seconds']['rub_palms'],
                         {'uncovered': 2, 'rub_palms': 2})
        with self.assertRaises(ValueError):
            evaluate(ref, model)


if __name__ == '__main__':
    unittest.main()
