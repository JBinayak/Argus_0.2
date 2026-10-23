"""Focused checks for data leakage, supervision masking, scoring and LoRA wiring."""
import copy
import json
from pathlib import Path
import re
import tempfile
import unittest

from qwen8b_common import PLAN, CLASSES, acceptance, metrics, parse_prediction, response_labels, sample_indices, validate_rows, verify_packet, write_json
from score_qwen8b import align


class SafetyAndEvaluationTests(unittest.TestCase):
    def test_answer_only_mask_and_prefix_failure(self):
        self.assertEqual(response_labels([11, 12, 13, 14], [11, 12]), [-100, -100, 13, 14])
        with self.assertRaises(ValueError): response_labels([11, 99, 13], [11, 12])
        with self.assertRaises(ValueError): response_labels([11], [11])

    def test_exact_output_and_invalid_score(self):
        self.assertEqual(parse_prediction(' rub_thumb\n'), 'rub_thumb')
        self.assertEqual(parse_prediction('It is rub_thumb'), 'invalid')
        result = metrics(['rub_thumb', 'rub_thumb'], ['rub_thumb', 'invalid'])
        self.assertEqual(result['correct'], 1)
        self.assertEqual(result['invalid_outputs'], 1)
        self.assertAlmostEqual(result['macro_f1'], 2/3)
        self.assertIsNone(result['per_class']['dry_hands']['f1'])

    def test_gate_requires_all_supported_classes_and_actual_adapter(self):
        zero = metrics(['rub_palms', 'rub_thumb'], ['invalid', 'invalid'])
        partial = metrics(['rub_palms', 'rub_thumb'], ['rub_palms', 'invalid'])
        good = metrics(['rub_palms', 'rub_thumb'], ['rub_palms', 'rub_thumb'])
        self.assertFalse(acceptance(partial, zero, zero, 1)['passed'])
        self.assertFalse(acceptance(good, zero, zero, 0)['passed'])
        self.assertTrue(acceptance(good, zero, zero, 1)['passed'])

    def test_sampling_is_distinct_and_endpoint_inclusive(self):
        for n in [16, 19, 94, 180]:
            indices = sample_indices(n)
            self.assertEqual(len(set(indices)), 16)
            self.assertEqual((indices[0], indices[-1]), (0, n-1))
        with self.assertRaises(ValueError): sample_indices(15)

    def test_prediction_alignment_rejects_leakage_duplicates_and_missing(self):
        rows = [{'id': 'a'}, {'id': 'b'}]
        self.assertEqual(align(rows, [{'id': 'b', 'raw_response': 'rub_thumb'}, {'id': 'a', 'raw_response': 'bad'}]), ['invalid', 'rub_thumb'])
        for ids in [['a'], ['a', 'a'], ['a', 'reserved']]:
            with self.assertRaises(ValueError): align(rows, [{'id': x, 'raw_response': 'rub_thumb'} for x in ids])

    def test_lora_regex_excludes_visual_and_output_head(self):
        match = re.compile(PLAN['target_modules']).fullmatch
        self.assertTrue(match('model.language_model.layers.0.self_attn.q_proj'))
        self.assertTrue(match('model.language_model.layers.2.mlp.down_proj'))
        self.assertFalse(match('model.visual.blocks.0.attn.qkv'))
        self.assertFalse(match('lm_head'))

    def test_real_packet_guards_when_available(self):
        root = Path(__file__).resolve().parents[1]/'outputs/datasets/qwen8b-lora-v1'
        if not root.exists():
            # The portable packet puts prepared data directly under data/.
            root = Path(__file__).resolve().parents[1]/'data'
        if not (root/'dataset.json').exists(): self.skipTest('Prepared dataset not present')
        data = verify_packet(root)
        self.assertEqual(data['native_frames_verified'], 3985)
        rows = data['segments']
        for mutation in ['reserved', 'approval', 'role', 'performance', 'sampling']:
            changed = copy.deepcopy(rows)
            if mutation == 'reserved': changed[0]['split'] = 'test_reserved'
            elif mutation == 'approval': changed[0]['training_approved'] = False
            elif mutation == 'role': changed[0]['source_collection'] = 'pskus'
            elif mutation == 'performance': changed[0]['performance_group'] = next(r['performance_group'] for r in rows if r['split']=='validation_development')
            else: changed[0]['native_indices'][0] = 1
            with self.assertRaises(ValueError): validate_rows(changed)


class TinyModelIntegrationTests(unittest.TestCase):
    def test_actual_qwen_video_lora_backward_and_reload(self):
        try:
            import torch
            from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration
            from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
            from safetensors.torch import load_file
        except ImportError:
            self.skipTest('Optional CPU model dependencies not installed')
        torch.manual_seed(17)
        config = Qwen3VLConfig(
            text_config={'vocab_size': 128, 'hidden_size': 32, 'intermediate_size': 64,
                         'num_hidden_layers': 2, 'num_attention_heads': 4, 'num_key_value_heads': 2,
                         'head_dim': 8, 'rope_scaling': {'rope_type': 'default', 'mrope_section': [1, 1, 2]},
                         'eos_token_id': 2, 'pad_token_id': 0},
            vision_config={'depth': 2, 'hidden_size': 32, 'intermediate_size': 64, 'num_heads': 4,
                           'out_hidden_size': 32, 'num_position_embeddings': 16,
                           'deepstack_visual_indexes': [0, 1]},
            image_token_id=120, video_token_id=121, vision_start_token_id=122, vision_end_token_id=123)
        base = Qwen3VLForConditionalGeneration(config)
        model = get_peft_model(base, LoraConfig(r=PLAN['lora_rank'], lora_alpha=PLAN['lora_alpha'],
                                               lora_dropout=0.0, target_modules=PLAN['target_modules'],
                                               bias='none', task_type='CAUSAL_LM'))
        trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        self.assertTrue(trainable)
        self.assertTrue(all('language_model' in n and 'lora_' in n for n, _ in trainable))
        self.assertTrue(all(not p.requires_grad for n, p in model.named_parameters() if '.visual.' in n))
        batch = {'input_ids': torch.tensor([[4, 122, 121, 123, 5, 6, 2]]),
                 'attention_mask': torch.ones((1, 7), dtype=torch.long),
                 'pixel_values_videos': torch.randn(4, 3*2*16*16),
                 'video_grid_thw': torch.tensor([[1, 2, 2]]),
                 'labels': torch.tensor([[-100, -100, -100, -100, -100, 6, 2]])}
        model.train(); loss = model(**batch, use_cache=False).loss
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(any(p.grad is not None and torch.count_nonzero(p.grad) for _, p in trainable))
        self.assertTrue(all(p.grad is None for n, p in model.named_parameters() if '.visual.' in n))
        torch.optim.AdamW([p for _, p in trainable], lr=0.001).step()
        model.eval()
        with torch.no_grad(): expected = model(**batch, use_cache=False).logits.clone()
        with tempfile.TemporaryDirectory() as temp:
            model.save_pretrained(temp, safe_serialization=True)
            state = load_file(str(Path(temp)/'adapter_model.safetensors'))
            with torch.no_grad():
                for _, p in trainable: p.zero_()
            status = set_peft_model_state_dict(model, state)
            self.assertFalse(status.unexpected_keys)
        with torch.no_grad(): actual = model(**batch, use_cache=False).logits
        self.assertTrue(torch.allclose(expected, actual, atol=1e-6, rtol=1e-6))
        # Exercise PEFT's actual generate wrapper with video arguments.
        with torch.no_grad():
            generated = model.generate(**{k: v for k, v in batch.items() if k != 'labels'},
                                       max_new_tokens=2, do_sample=False)
        self.assertGreater(generated.shape[1], batch['input_ids'].shape[1])


if __name__ == '__main__':
    unittest.main()
