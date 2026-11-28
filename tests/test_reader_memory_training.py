"""Native shared training, warmup/joint LoRA, and exact connector disk replay."""
import copy
import tempfile
import unittest
from unittest.mock import patch

import torch

from cached_reader_memory import CachedReaderMemory
from pgmvlm.models import candidate_scores
from pgmvlm.extensions.probe_diagnostics import tensor_digest
from test_fusion_training import tiny_run, Banks
from tools import train_cached_interleave as trainer


class ReaderMemoryTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.use_deterministic_algorithms(True)

    def test_warmup_joint_native_parity_permutation_and_disk_replay(self):
        for design in ('reader','kv_memory'):
            with self.subTest(design=design),tempfile.TemporaryDirectory() as directory, \
                    patch.object(trainer,'candidate_scores',side_effect=lambda m,b,s,d,t:candidate_scores(m,b,s,d,torch.float32)), \
                    patch.object(trainer,'require_headroom'), \
                    patch.object(torch.cuda,'get_rng_state_all',return_value=[]), \
                    patch.object(torch.cuda,'set_rng_state_all'):
                run=tiny_run(directory)
                run.connector.remove();run.design=design
                run.model.eval()
                batch,_=run.batch({'id':'q'})
                with torch.no_grad():native=candidate_scores(run.model,batch,run.st,run.device,torch.float32)
                run.connector=CachedReaderMemory(run.bb,design,layer_index=1,width=16,heads=4)
                self.addCleanup(run.connector.remove)
                self.assertFalse(hasattr(run.bb.model,'pretrained_connector'))
                self.assertFalse(any('core.' in n for n,p in run.model.named_parameters()))
                run.banks=Banks(q=torch.randn(1,8,9,32))
                run.all_params=list(run.connector.parameters())+[p for _,p in run.lora]
                run.opt=torch.optim.AdamW([
                    dict(params=list(run.connector.parameters()),kind='connector',lr=0.,weight_decay=.01),
                    dict(params=[p for _,p in run.lora],kind='lora',lr=0.,weight_decay=.01)])
                frozen=[(n,p) for n,p in run.model.named_parameters() if 'lora_' not in n]
                before=tensor_digest(frozen)
                initial_connector=copy.deepcopy(run.connector.state_dict())
                torch.testing.assert_close(run.scores({'id':'q'})[0],native,rtol=0,atol=0)
                first=run.step(0)
                self.assertEqual(first['phase'],'connector_only')
                self.assertEqual(first['gradient_groups']['lora'],0)
                self.assertEqual(tensor_digest(run.lora),run.initial_lora_hash)
                second=run.step(1)
                self.assertEqual(second['phase'],'joint')
                self.assertGreater(second['gradient_groups']['lora'],0)
                self.assertGreater(second['gradient_groups']['connector'],0)
                self.assertTrue(any(not torch.equal(t,initial_connector[n]) for n,t in run.connector.state_dict().items()))
                run.progress.update(update=2,examples=32)
                run.save()
                expected_loss=run.step(2)['loss']
                expected=copy.deepcopy((run.model.state_dict(),run.connector.state_dict()))
                run.restore()
                self.assertEqual(run.step(2)['loss'],expected_loss)
                for state,ref in zip((run.model.state_dict(),run.connector.state_dict()),expected):
                    for n,t in state.items():torch.testing.assert_close(t,ref[n],rtol=0,atol=0)
                run.model.eval();run.connector.eval()
                order=[6,2,0,7,3,5,1,4]
                with torch.no_grad():
                    original,_=run.scores({'id':'q'})
                    permuted,_=run.scores({'id':'q'},order)
                    torch.testing.assert_close(permuted,original[:,order],rtol=1e-5,atol=1e-6)
                    native_now=candidate_scores(run.model,batch,run.st,run.device,torch.float32)
                    run.connector.branch_off=True
                    torch.testing.assert_close(run.scores({'id':'q'})[0],native_now,rtol=0,atol=0)
                self.assertEqual(tensor_digest(frozen),before)
                self.assertTrue(all(not p.requires_grad and p.grad is None for _,p in frozen))
                self.assertFalse(run.connector.controller.enabled)
                self.assertIsNone(run.connector.controller.bank)
                self.assertEqual(run.connector_config()['mode'],design)

    def test_context_cleanup_on_error_and_frozen_base_guard(self):
        with tempfile.TemporaryDirectory() as directory:
            run=tiny_run(directory);run.connector.remove()
            c=CachedReaderMemory(run.bb,'reader',layer_index=1,width=16,heads=4)
            with self.assertRaisesRegex(RuntimeError,'intentional'):
                with c.question(torch.zeros(8,9,32)):
                    raise RuntimeError('intentional')
            self.assertIsNone(c.controller.bank);self.assertFalse(c.controller.enabled)
            c.remove()
            fixed=next(p for n,p in run.model.named_parameters() if 'lora_' not in n)
            fixed.requires_grad_(True)
            with self.assertRaisesRegex(ValueError,'Freeze the original'):
                CachedReaderMemory(run.bb,'reader',layer_index=1,width=16,heads=4)
