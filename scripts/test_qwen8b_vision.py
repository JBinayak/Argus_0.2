"""Actual tiny Qwen video test for paired warm start, visual gradients, and saved reload."""
import copy
from pathlib import Path
import tempfile
import unittest
from refine_qwen8b_vision import add_adapters,plan
from refine_qwen8b_choices import choice_logits


class VisionContinuationTests(unittest.TestCase):
    def test_actual_paired_warm_start_backward_and_reload(self):
        import torch
        from transformers import Qwen3VLConfig,Qwen3VLForConditionalGeneration
        from peft import get_peft_model_state_dict,set_peft_model_state_dict
        from safetensors.torch import load_file
        torch.manual_seed(17)
        config=Qwen3VLConfig(text_config={'vocab_size':128,'hidden_size':32,'intermediate_size':64,
            'num_hidden_layers':2,'num_attention_heads':4,'num_key_value_heads':2,'head_dim':8,
            'rope_scaling':{'rope_type':'default','mrope_section':[1,1,2]},'eos_token_id':2,'pad_token_id':0},
            vision_config={'depth':2,'hidden_size':32,'intermediate_size':64,'num_heads':4,
            'out_hidden_size':32,'num_position_embeddings':16,'deepstack_visual_indexes':[0,1]},
            image_token_id=120,video_token_id=121,vision_start_token_id=122,vision_end_token_id=123)
        from peft import LoraConfig,get_peft_model
        base=Qwen3VLForConditionalGeneration(config)
        original=get_peft_model(copy.deepcopy(base),LoraConfig(r=8,lora_alpha=16,lora_dropout=.05,
            target_modules=plan('language')['target_modules'],bias='none',task_type='CAUSAL_LM'))
        batch={'input_ids':torch.tensor([[4,122,121,123,5]]),'attention_mask':torch.ones((1,5),dtype=torch.long),
            'pixel_values_videos':torch.randn(4,3*2*16*16),'video_grid_thw':torch.tensor([[1,2,2]])}
        ids=list(range(10,19));original.train()
        value=torch.nn.functional.cross_entropy(choice_logits(original,batch,ids).unsqueeze(0),torch.tensor([3]))
        value.backward();torch.optim.AdamW([p for p in original.parameters() if p.requires_grad],lr=.001).step()
        incumbent={k:v.clone() for k,v in get_peft_model_state_dict(original).items()}
        original.eval()
        with torch.no_grad():expected=choice_logits(original,batch,ids)
        for arm in ['language','vision']:
            model=add_adapters(copy.deepcopy(base),arm,incumbent);model.eval()
            with torch.no_grad():self.assertTrue(torch.equal(expected,choice_logits(model,batch,ids)))
            self.assertTrue(all(not p.requires_grad for n,p in model.named_parameters() if 'lora_' not in n))
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
            model.train();value=torch.nn.functional.cross_entropy(choice_logits(model,batch,ids).unsqueeze(0),torch.tensor([3]))
            value.backward()
            for group in (['language_model','visual'] if arm=='vision' else ['language_model']):
                grads=[p.grad for n,p in model.named_parameters() if p.requires_grad and '.'+group+'.' in n and p.grad is not None]
                self.assertTrue(grads);self.assertTrue(all(torch.isfinite(g).all() for g in grads))
                self.assertTrue(any(torch.count_nonzero(g) for g in grads))
            if arm=='language':self.assertTrue(all(p.grad is None for n,p in model.named_parameters() if '.visual.' in n))
            params=[p for p in model.parameters() if p.requires_grad]
            torch.optim.AdamW(params,lr=.001).step();model.eval()
            with torch.no_grad():before=choice_logits(model,batch,ids)
            with tempfile.TemporaryDirectory() as directory:
                model.save_pretrained(directory,safe_serialization=True)
                state=load_file(str(Path(directory)/'adapter_model.safetensors'))
                with torch.no_grad():
                    for param in params:param.zero_()
                self.assertFalse(set_peft_model_state_dict(model,state).unexpected_keys)
            with torch.no_grad():self.assertTrue(torch.equal(before,choice_logits(model,batch,ids)))
        with self.assertRaisesRegex(ValueError,'language tensors'):
            add_adapters(copy.deepcopy(base),'vision',{})


if __name__=='__main__':unittest.main()
