"""Choice-token stability, supervision isolation and actual tiny Qwen LoRA gradients."""
import copy
import tempfile
from pathlib import Path
import unittest

from refine_qwen8b_choices import choice_logits,code_ids,plan,rank_record,CLASSES
from qwen8b_common import PROMPT,PLAN


class ChoiceObjectiveTests(unittest.TestCase):
    def test_real_tokenizer_codes_are_distinct_and_single_token(self):
        from transformers import AutoProcessor
        root=Path(__file__).resolve().parents[1]/'outputs/models/qwen8b-processor'
        processor=AutoProcessor.from_pretrained(root,local_files_only=True,trust_remote_code=False)
        ids=code_ids(processor,plan(PROMPT)['prompt'])
        self.assertEqual(len(set(ids)),9)
        self.assertEqual([processor.tokenizer.decode([i]) for i in ids],list('ABCDEFGHI'))

    def test_selection_uses_classification_before_answer_likelihood(self):
        a={'validation':{'macro_f1':.4,'correct':20},'validation_loss':2.0}
        b={'validation':{'macro_f1':.3,'correct':30},'validation_loss':.1}
        self.assertGreater(rank_record(a),rank_record(b))
        c=copy.deepcopy(a);c['validation']['correct']=21
        self.assertGreater(rank_record(c),rank_record(a))

    def test_actual_qwen_choice_backward_and_saved_adapter_reload(self):
        import torch
        from transformers import Qwen3VLConfig,Qwen3VLForConditionalGeneration
        from peft import LoraConfig,get_peft_model,set_peft_model_state_dict
        from safetensors.torch import load_file
        torch.manual_seed(17)
        cfg=Qwen3VLConfig(text_config={'vocab_size':128,'hidden_size':32,'intermediate_size':64,
             'num_hidden_layers':2,'num_attention_heads':4,'num_key_value_heads':2,'head_dim':8,
             'rope_scaling':{'rope_type':'default','mrope_section':[1,1,2]},'eos_token_id':2,'pad_token_id':0},
             vision_config={'depth':2,'hidden_size':32,'intermediate_size':64,'num_heads':4,
             'out_hidden_size':32,'num_position_embeddings':16,'deepstack_visual_indexes':[0,1]},
             image_token_id=120,video_token_id=121,vision_start_token_id=122,vision_end_token_id=123)
        model=get_peft_model(Qwen3VLForConditionalGeneration(cfg),LoraConfig(r=8,lora_alpha=16,
              lora_dropout=0.0,target_modules=PLAN['target_modules'],bias='none',task_type='CAUSAL_LM'))
        batch={'input_ids':torch.tensor([[4,122,121,123,5]]),'attention_mask':torch.ones((1,5),dtype=torch.long),
               'pixel_values_videos':torch.randn(4,3*2*16*16),'video_grid_thw':torch.tensor([[1,2,2]])}
        ids=list(range(10,19));model.train()
        logits=choice_logits(model,batch,ids);loss=torch.nn.functional.cross_entropy(logits.unsqueeze(0),torch.tensor([3]))
        loss.backward();params=[p for p in model.parameters() if p.requires_grad]
        self.assertTrue(any(p.grad is not None and torch.count_nonzero(p.grad) for p in params))
        self.assertTrue(all(p.grad is None for n,p in model.named_parameters() if '.visual.' in n))
        torch.optim.AdamW(params,lr=.001).step();model.eval()
        with torch.no_grad():before=choice_logits(model,batch,ids).clone()
        with tempfile.TemporaryDirectory() as temp:
            model.save_pretrained(temp,safe_serialization=True)
            state=load_file(str(Path(temp)/'adapter_model.safetensors'))
            with torch.no_grad():
                for p in params:p.zero_()
            status=set_peft_model_state_dict(model,state);self.assertFalse(status.unexpected_keys)
        with torch.no_grad():after=choice_logits(model,batch,ids)
        self.assertTrue(torch.allclose(before,after,atol=1e-6,rtol=1e-6))


if __name__=='__main__':unittest.main()
