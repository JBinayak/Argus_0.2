"""Reject damaged transfers and invalid adapter tensors without an 8B model."""
import json
from pathlib import Path
import tempfile
import unittest

from qwen8b_v2_common import PLAN,sha256,write_json
from verify_qwen8b_v2_result import verify_adapter,verify_manifest


class V2ResultIntegrity(unittest.TestCase):
    def test_transfer_corruption_extra_and_missing_files(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);item=root/'selection.json';item.write_text('{}\n')
            write_json(root/'result-manifest.json',{'files_sha256':{'selection.json':sha256(item)}})
            self.assertEqual(verify_manifest(root)['files_verified'],1)
            item.write_text('changed')
            with self.assertRaises(ValueError):verify_manifest(root)
            item.write_text('{}\n');extra=root/'extra';extra.write_text('unexpected')
            with self.assertRaises(ValueError):verify_manifest(root)
            extra.unlink();item.unlink()
            with self.assertRaises(ValueError):verify_manifest(root)

    def test_nonfinite_or_foreign_adapter_rejected(self):
        import numpy as np
        from safetensors.numpy import save_file
        names=['base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_'+s+'.weight' for s in ['A','B']]
        values={name:np.ones((8,8),dtype=np.float32) for name in names}
        model={'trainable_names':[n.replace('.weight','.default.weight') for n in names],
               'trainable_parameters':128}
        config={'r':8,'lora_alpha':16,'lora_dropout':0.05,'target_modules':PLAN['target_modules'],
                'bias':'none','peft_type':'LORA','task_type':'CAUSAL_LM','modules_to_save':None,
                'base_model_name_or_path':'/snapshots/'+PLAN['model_revision']}
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);write_json(root/'adapter_config.json',config)
            weights=root/'adapter_model.safetensors';save_file(values,weights)
            self.assertTrue(verify_adapter(root,model)['all_finite'])
            values[names[1]][0,0]=np.nan;save_file(values,weights)
            with self.assertRaises(ValueError):verify_adapter(root,model)
            values[names[1]][0,0]=1
            values['model.visual.unapproved.weight']=np.ones((8,8),dtype=np.float32)
            save_file(values,weights)
            with self.assertRaises(ValueError):verify_adapter(root,model)


if __name__=='__main__':unittest.main()
