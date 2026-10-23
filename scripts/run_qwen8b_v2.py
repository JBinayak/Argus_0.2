#!/usr/bin/env python3
"""Hopper reviewed-data v2 QLoRA comparison. Heavy imports are deferred to GPU commands."""
import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import random
import shutil
import subprocess
import time

from qwen8b_v2_common import PLAN, PROMPT, child, response_labels, sha256, verify_packet, write_json


def verify_source(root):
    manifest = json.loads((root/'packet-manifest.json').read_text())
    actual = {p.relative_to(root).as_posix() for p in root.rglob('*')
              if p.is_file() and p != root/'packet-manifest.json' and '__pycache__' not in p.parts}
    if actual != set(manifest['files_sha256']):
        raise ValueError('Missing or extra launch packet file')
    if json.loads((root/'experiment-plan.json').read_text()) != PLAN:
        raise ValueError('Frozen v2 experiment plan changed')
    for name, expected in manifest['files_sha256'].items():
        if sha256(child(root, name)) != expected:
            raise ValueError('Launch packet changed: '+name)
    return sha256(root/'packet-manifest.json')


def messages(answer=None):
    # Deliberately no clip ID, source, expected step, absolute timestamp or evidence text.
    result = [{'role': 'user', 'content': [{'type': 'video'}, {'type': 'text', 'text': PROMPT}]}]
    if answer is not None:
        result.append({'role': 'assistant', 'content': answer})
    return result


def encode(processor, root, row, supervised=True):
    import numpy as np
    from PIL import Image
    from transformers.video_utils import VideoMetadata
    import torch
    frames = []
    for frame in row['frames']:
        with Image.open(child(root, frame['path'])) as image:
            frames.append(np.array(image.convert('RGB')))
    video = np.stack(frames)

    def process(text):
        # The pinned Qwen timestamp calculation divides temporal coordinates by fps.
        # Second-valued indices and fps=1 preserve irregular native PTS; no resampling.
        metadata = VideoMetadata(total_num_frames=row['native_frame_count'], fps=1.0,
                                 frames_indices=[frame['seconds'] for frame in row['frames']])
        return processor(text=[text], videos=[video], video_metadata=[metadata],
                         do_sample_frames=False, do_resize=False, return_tensors='pt')

    prefix = processor.apply_chat_template(messages(), tokenize=False, add_generation_prompt=True)
    inputs = process(prefix)
    if supervised:
        full = processor.apply_chat_template(messages(row['action']), tokenize=False, add_generation_prompt=False)
        complete = process(full)
        labels = response_labels(complete['input_ids'][0].tolist(), inputs['input_ids'][0].tolist())
        complete['labels'] = torch.tensor([labels], dtype=torch.long)
        inputs = complete
    if inputs['input_ids'].shape[1] > PLAN['max_sequence_tokens']:
        raise ValueError('Context limit exceeded; never truncate video or answers')
    # Fixed 16x320x576 input produces temporal/spatial grid 8x20x36.
    if inputs['video_grid_thw'].tolist() != [[8, 20, 36]]:
        raise ValueError('Unexpected temporal/spatial video grid')
    return inputs


def cpu_check(root, processor_path, output):
    import hashlib
    import torch
    from transformers import AutoProcessor
    verify_source(root)
    expected = {r['id']: r for r in json.loads((root/'data/processor-check.json').read_text())['checks']}
    data = verify_packet(root/'data', pixels=True)
    processor = AutoProcessor.from_pretrained(processor_path, local_files_only=True, trust_remote_code=False)
    checks = []
    # All classes and every input length pass the real tokenizer/processor.
    for row in data['segments']:
        inputs = encode(processor, root/'data', row)
        prefix = encode(processor, root/'data', row, supervised=False)
        reference = expected[row['id']]
        if (hashlib.sha256(prefix['input_ids'].numpy().tobytes()).hexdigest() != reference['prefix_input_ids_sha256']
                or hashlib.sha256(prefix['pixel_values_videos'].numpy().tobytes()).hexdigest() != reference['normalized_video_sha256']):
            raise ValueError('V2 trainer inputs differ from the reviewed processor report')
        if not torch.equal(inputs['input_ids'][0,:prefix['input_ids'].shape[1]],prefix['input_ids'][0]):
            raise ValueError('Supervised prefix changed')
        target_ids = inputs['labels'][0][inputs['labels'][0] != -100].tolist()
        answer = processor.tokenizer.decode(target_ids, skip_special_tokens=True).strip()
        if answer != row['action'] or processor.tokenizer.eos_token_id not in target_ids:
            raise ValueError('Answer mask/end token mismatch')
        checks.append({'id': row['id'], 'input_tokens': inputs['input_ids'].shape[1],
                       'answer_tokens': len(target_ids), 'grid': inputs['video_grid_thw'].tolist()})
    record = {'passed': True, 'examples': len(checks), 'checks': checks, 'weights_loaded': False,
              'training_started': False, 'reviewed_input_hashes_matched': len(checks), 'packet_manifest_sha256': sha256(root/'packet-manifest.json'), 'transformers': importlib.metadata.version('transformers')}
    write_json(output, record)
    return record


def preflight(root):
    import torch
    source_sha = verify_source(root)
    data = verify_packet(root/'data', pixels=True)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('CUDA GPU with BF16 support required')
    free, total = torch.cuda.mem_get_info(0)
    if free < 20 * 1024**3:
        raise RuntimeError('Need at least 20 GiB currently free GPU memory for the initial smoke; this is not a fit guarantee')
    versions = {n: importlib.metadata.version(n) for n in
                ['torch', 'torchvision', 'transformers', 'peft', 'bitsandbytes', 'accelerate', 'numpy', 'Pillow']}
    expected = {'torch': '2.11.0+cu128', 'torchvision': '0.26.0+cu128',
                'transformers': '4.57.6', 'peft': '0.17.1', 'bitsandbytes': '0.50.2',
                'accelerate': '1.11.0', 'numpy': '2.2.6', 'Pillow': '11.3.0'}
    if versions != expected:
        raise RuntimeError('Runtime drift; review before changing controls: '+json.dumps(versions))
    return data, {'packet_manifest_sha256': source_sha, 'data_manifest_sha256': sha256(root/'data/manifest.json'),
                  'plan_sha256': sha256(root/'experiment-plan.json'), 'python': platform.python_version(),
                  'versions': versions, 'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(0),
                  'free_gpu_bytes': free, 'total_gpu_bytes': total}


def load_model(cache, processor_path):
    import torch
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from huggingface_hub import snapshot_download
    # Revision is immutable; downloaded assets are local-only for subsequent loads.
    snapshot = Path(snapshot_download(PLAN['model_id'], revision=PLAN['model_revision'], cache_dir=cache,
                                     allow_patterns=['*.json', '*.txt', '*.safetensors']))
    if snapshot.name != PLAN['model_revision']:
        raise ValueError('Model revision differs')
    for asset in processor_path.iterdir():
        if asset.is_file() and sha256(snapshot/asset.name) != sha256(asset):
            raise ValueError('Cached model processor differs from the checked launch processor: '+asset.name)
    processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                              bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
                              llm_int8_skip_modules=['visual', 'lm_head'])
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        snapshot, quantization_config=quant, dtype=torch.bfloat16, device_map={'': 0},
        attn_implementation='sdpa', local_files_only=True, trust_remote_code=False)
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                            gradient_checkpointing_kwargs={'use_reentrant': False})
    # PEFT promotes unquantized base weights to FP32. Restore frozen vision to BF16 for memory.
    model.model.visual.to(dtype=torch.bfloat16)
    model = get_peft_model(model, LoraConfig(r=PLAN['lora_rank'], lora_alpha=PLAN['lora_alpha'],
                          lora_dropout=PLAN['lora_dropout'], target_modules=PLAN['target_modules'],
                          bias='none', task_type='CAUSAL_LM'))
    names = [name for name, p in model.named_parameters() if p.requires_grad]
    if not names or any('lora_' not in name or 'language_model' not in name for name in names):
        raise ValueError('Unexpected trainable parameters')
    model.print_trainable_parameters()
    weights = {p.name: sha256(p) for p in sorted(snapshot.glob('*.safetensors'))}
    return model, processor, {'model_revision': snapshot.name, 'weights_sha256': weights,
                               'trainable_names': names, 'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad)}


def device_inputs(inputs):
    return {k: v.to('cuda:0') for k, v in inputs.items()}


def forward_loss(model, inputs):
    import torch
    with torch.autocast('cuda', dtype=torch.bfloat16):
        loss = model(**inputs, use_cache=False).loss
    if not torch.isfinite(loss):
        raise ValueError('Non-finite answer loss')
    return loss


def validation_loss(model, processor, data_root, rows, base=False):
    import torch
    model.eval(); losses = []
    with (model.disable_adapter() if base else nullcontext()), torch.no_grad():
        for row in rows:
            losses.append(float(forward_loss(model, device_inputs(encode(processor, data_root, row))).item()))
    return sum(losses) / len(losses)


def predict(model, processor, data_root, rows, output, base=False):
    import torch
    records = []; model.eval()
    with (model.disable_adapter() if base else nullcontext()), torch.inference_mode():
        for row in rows:
            inputs = device_inputs(encode(processor, data_root, row, supervised=False))
            torch.cuda.synchronize(); started = time.monotonic()
            with torch.autocast('cuda', dtype=torch.bfloat16):
                generated = model.generate(**inputs, max_new_tokens=PLAN['max_new_tokens'],
                                           do_sample=False, num_beams=1, use_cache=True,
                                           pad_token_id=processor.tokenizer.pad_token_id,
                                           eos_token_id=processor.tokenizer.eos_token_id)
            torch.cuda.synchronize()
            raw = processor.tokenizer.decode(generated[0, inputs['input_ids'].shape[1]:], skip_special_tokens=True)
            records.append({'id': row['id'], 'raw_response': raw, 'seconds': time.monotonic()-started})
            print('PREDICTED', row['id'], repr(raw), flush=True)
    write_json(output, records)
    return records


def smoke(model, processor, data_root, rows, output):
    """One update on the longest token sequence, then adapter save/reload parity."""
    import torch
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    row = None; inputs = None
    for candidate in rows:
        encoded = encode(processor, data_root, candidate)
        if inputs is None or encoded['input_ids'].shape[1] > inputs['input_ids'].shape[1]:
            row, inputs = candidate, encoded
    del encoded
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=PLAN['learning_rate'], weight_decay=PLAN['weight_decay'])
    inputs = device_inputs(inputs); model.train()
    loss = forward_loss(model, inputs); loss.backward()
    gradients = [p.grad for p in params if p.grad is not None]
    if not gradients or not all(torch.isfinite(g).all().item() for g in gradients) or not any(torch.count_nonzero(g).item() for g in gradients):
        raise ValueError('Adapter gradients absent/non-finite/zero')
    torch.nn.utils.clip_grad_norm_(params, PLAN['max_grad_norm'], error_if_nonfinite=True)
    optimizer.step(); optimizer.zero_grad(set_to_none=True)
    model.save_pretrained(output/'smoke-adapter', safe_serialization=True)
    model.eval()
    with torch.no_grad():
        before = float(forward_loss(model, inputs).item())
    state = load_file(str(output/'smoke-adapter/adapter_model.safetensors'))
    # Force a real reload check by clearing all trainable values first.
    with torch.no_grad():
        for p in params:
            p.zero_()
    result = set_peft_model_state_dict(model, state)
    if result.unexpected_keys:
        raise ValueError('Adapter reload has unexpected keys')
    with torch.no_grad():
        after = float(forward_loss(model, inputs).item())
    if not math.isclose(before, after, rel_tol=1e-5, abs_tol=1e-5):
        raise ValueError('Adapter reload changed evaluation loss')
    return {'passed': True, 'stress_clip': row['id'], 'input_tokens': inputs['input_ids'].shape[1],
            'loss': float(loss.item()), 'saved_loss': before, 'reloaded_loss': after,
            'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
            'peak_reserved_bytes': torch.cuda.max_memory_reserved(),
            'scope': 'Disposable training-only smoke; next launch reloads pristine base and adapters.'}


def train(model, processor, data_root, data, output):
    import torch
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    from score_qwen8b_v2 import score
    training = [r for r in data['segments'] if r['split'] == 'train_development']
    validation = [r for r in data['segments'] if r['split'] == 'validation_development']
    baseline_loss = validation_loss(model, processor, data_root, validation, base=True)
    predict(model, processor, data_root, validation, output/'base-predictions.json', base=True)
    history = [{'epoch': 0, 'validation_loss': baseline_loss}]
    best = baseline_loss; selected_epoch = 0; update = 0
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=PLAN['learning_rate'], weight_decay=PLAN['weight_decay'])
    for epoch in range(1, PLAN['epochs']+1):
        order = list(training); random.Random(PLAN['seed']+epoch).shuffle(order)
        model.train(); losses = []
        for start in range(0, len(order), PLAN['gradient_accumulation']):
            batch = order[start:start+PLAN['gradient_accumulation']]
            optimizer.zero_grad(set_to_none=True)
            for row in batch:
                loss = forward_loss(model, device_inputs(encode(processor, data_root, row)))
                (loss / len(batch)).backward(); losses.append(float(loss.item()))
            norm = torch.nn.utils.clip_grad_norm_(params, PLAN['max_grad_norm'], error_if_nonfinite=True)
            optimizer.step(); update += 1
            print('UPDATE', epoch, update, 'mean_loss', sum(losses[-len(batch):])/len(batch), 'grad_norm', float(norm), flush=True)
        val = validation_loss(model, processor, data_root, validation)
        checkpoint = output/f'epoch-{epoch:02d}'
        model.save_pretrained(checkpoint, safe_serialization=True)
        history.append({'epoch': epoch, 'training_loss': sum(losses)/len(losses), 'validation_loss': val})
        if val < best:
            best = val; selected_epoch = epoch
        write_json(output/'history.json', history)
        print('EPOCH', epoch, 'validation_loss', val, 'selected', selected_epoch, flush=True)
    if selected_epoch:
        state = load_file(str(output/f'epoch-{selected_epoch:02d}/adapter_model.safetensors'))
        status = set_peft_model_state_dict(model, state)
        if status.unexpected_keys:
            raise ValueError('Selected adapter reload failed')
        replay = validation_loss(model, processor, data_root, validation)
        if not math.isclose(replay, best, rel_tol=1e-4, abs_tol=1e-4):
            raise ValueError('Selected adapter loss replay failed')
        predict(model, processor, data_root, validation, output/'selected-predictions.json')
        model.save_pretrained(output/'selected-adapter', safe_serialization=True)
    else:
        shutil.copy2(output/'base-predictions.json', output/'selected-predictions.json')
    selection = {'selected_epoch': selected_epoch, 'selected_validation_loss': best,
                 'base_validation_loss': baseline_loss, 'optimizer_updates': update, 'reserved_test_accessed': False}
    write_json(output/'selection.json', selection)
    report = score(data_root, output)
    write_json(output/'metrics.json', report)
    return selection


def main(args):
    root = args.packet.resolve()
    if args.command == 'verify':
        verify_source(root); data = verify_packet(root/'data', pixels=True)
        print('PACKET_VERIFIED', len(data['segments'])); return
    if args.command == 'cpu-check':
        report = cpu_check(root, args.processor, args.output)
        print('CPU_PROCESSOR_VERIFIED', report['examples'], 'examples; report:', args.output); return
    import torch
    from transformers import set_seed
    data, runtime = preflight(root)
    output = args.output.resolve()
    if output.exists():
        raise ValueError('Output exists; use a new run name to preserve it')
    if args.command == 'train':
        if not args.smoke:
            raise ValueError('A successful GPU smoke record is required')
        ready = json.loads(args.smoke.read_text())
        if (ready['status'] != 'completed' or ready['command'] != 'smoke' or not ready['result']['passed']
                or any(ready['runtime'][key] != runtime[key] for key in ['packet_manifest_sha256', 'versions', 'gpu'])):
            raise ValueError('Smoke belongs to a different packet/runtime/GPU')
    if shutil.disk_usage(output.parent if output.parent.exists() else root).free < 22_000_000_000:
        raise RuntimeError('Need 22 GB disk free for model cache and adapters')
    output.mkdir(parents=True)
    record = {'status': 'started', 'command': args.command, 'runtime': runtime,
              'started_utc': datetime.now(timezone.utc).isoformat(), 'reserved_test_accessed': False}
    write_json(output/'run.json', record)
    freeze = subprocess.check_output([os.sys.executable, '-m', 'pip', 'freeze'], text=True)
    (output/'packages.txt').write_text(freeze)
    try:
        set_seed(PLAN['seed']); torch.cuda.reset_peak_memory_stats()
        model, processor, model_record = load_model(args.cache, root/'processor')
        write_json(output/'model.json', model_record)
        if args.command == 'smoke':
            rows = [r for r in data['segments'] if r['split'] == 'train_development']
            result = smoke(model, processor, root/'data', rows, output)
        else:
            result = train(model, processor, root/'data', data, output)
        record.update(status='completed', result=result, completed_utc=datetime.now(timezone.utc).isoformat(),
                      peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved())
    except Exception as exc:
        record.update(status='failed', error=type(exc).__name__+': '+str(exc))
        write_json(output/'run.json', record)
        raise
    write_json(output/'run.json', record)
    write_json(output/'result-manifest.json', {'files_sha256': {p.relative_to(output).as_posix(): sha256(p)
                                                              for p in sorted(output.rglob('*')) if p.is_file()}})
    print('COMPLETED', args.command, output, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['verify', 'cpu-check', 'smoke', 'train'])
    p.add_argument('--packet', type=Path, required=True)
    p.add_argument('--output', type=Path)
    p.add_argument('--processor', type=Path)
    p.add_argument('--smoke', type=Path)
    p.add_argument('--cache', type=Path)
    a = p.parse_args()
    if a.command != 'verify' and a.output is None:
        p.error('--output is required')
    if a.command == 'cpu-check' and a.processor is None:
        p.error('--processor is required')
    main(a)
