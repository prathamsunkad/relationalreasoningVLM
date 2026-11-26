"""Shared training/resume path with a real tiny InternVL fusion connector."""
import copy
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from tools import train_cached_interleave as trainer
from pgmvlm.models import candidate_scores
from test_cached_fusion import setup
from cached_fusion import CachedFusion
from test_cached_interleave import train_lora


class Banks(dict):
    extracted = 0
    def flush(self):
        pass


def tiny_run(directory):
    model, batch, bb, _, _, _, features, inside = setup()
    train_lora(model)
    run = trainer.Run.__new__(trainer.Run)
    run.design, run.control = 'fusion', False
    run.model, run.bb, run.device = model, bb, torch.device('cpu')
    run.connector = CachedFusion(bb)
    run.fusion_grid, run.fusion_inside = (2, 2), inside
    run.st = SimpleNamespace(yes_id=10, no_id=11)
    run.plan, run.out = {'connector_design': 'fusion', 'test': 'tiny-native'}, Path(directory)
    run.identity = trainer.contract(run.plan)
    run.teacher, run.teacher_frozen_hash = None, None
    run.banks = Banks(q=features[None])
    run.lora = [(n,p) for n,p in model.named_parameters() if 'lora_' in n]
    run.initial_lora_hash = trainer.tensor_digest(run.lora)
    run.all_params = list(run.connector.parameters()) + [p for _,p in run.lora]
    run.opt = torch.optim.AdamW([
        dict(params=list(run.connector.parameters()),kind='connector',lr=0.,weight_decay=.01),
        dict(params=[p for _,p in run.lora],kind='lora',lr=0.,weight_decay=.01)])
    run.total, run.frozen_steps, run.warmup = 4, 1, 1
    run.train = [dict(id='q')] * 64
    run.progress = dict(update=0,examples=0,best_loss=1.,best_checkpoint=None,pending_validation=False)
    def batch_for(row, permutation=None):
        if permutation is None:
            return batch, None
        other = {k:v[permutation] if k != 'targets' else torch.tensor([permutation.index(int(v))])
                 for k,v in batch.items()}
        return other, None
    run.batch = batch_for
    return run


class FusionTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.use_deterministic_algorithms(True)

    def test_shared_phase_scoring_checkpoint_and_exact_next_update(self):
        def cpu_scores(model,batch,st,device,dtype):
            return candidate_scores(model,batch,st,device,torch.float32)
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(trainer,'candidate_scores',side_effect=cpu_scores), \
                patch.object(trainer,'require_headroom'), \
                patch.object(torch.cuda,'get_rng_state_all',return_value=[]), \
                patch.object(torch.cuda,'set_rng_state_all'):
            run = tiny_run(directory)
            self.addCleanup(run.connector.remove)
            frozen = {n:p.detach().clone() for n,p in run.model.named_parameters() if 'lora_' not in n}
            first = run.step(0)
            self.assertEqual(first['phase'],'connector_only')
            self.assertEqual(first['gradient_groups']['lora'],0.)
            self.assertNotIn('gain',first)
            self.assertIn('fusion_native_weight',first)
            second = run.step(1)
            self.assertEqual(second['phase'],'joint')
            self.assertGreater(second['gradient_groups']['lora'],0.)
            self.assertGreater(second['gradient_groups']['connector'],0.)
            run.model.eval();run.connector.eval()
            with torch.no_grad():
                original, _ = run.scores({'id':'q'})
                order=[6,2,0,7,3,5,1,4]
                permuted, target = run.scores({'id':'q'},order)
                torch.testing.assert_close(permuted,original[:,order],rtol=1e-5,atol=1e-6)
                self.assertEqual(int(target),order.index(2))
            run.progress.update(update=2,examples=32)
            run.save()
            cfg=json.loads((run.out/'last/connector.json').read_text())
            self.assertEqual(cfg,dict(reference='relational/relvlm.py',mode='fusion',tokens=0,
                                      input_dim=32,merged_grid=[2,2],initial_native_weight=.9))
            expected_loss=run.step(2)['loss']
            expected=copy.deepcopy((run.model.state_dict(),run.connector.state_dict(),torch.get_rng_state()))
            run.restore()
            self.assertEqual(run.progress['update'],2)
            self.assertEqual(run.step(2)['loss'],expected_loss)
            for state,target_state in zip((run.model.state_dict(),run.connector.state_dict()),expected[:2]):
                for name,value in state.items():
                    torch.testing.assert_close(value,target_state[name],rtol=0,atol=0)
            torch.testing.assert_close(torch.get_rng_state(),expected[2],rtol=0,atol=0)
            for name,p in run.model.named_parameters():
                if name in frozen:
                    torch.testing.assert_close(p,frozen[name],rtol=0,atol=0)
                    self.assertIsNone(p.grad)

    def test_schedule_and_bounded_cache_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            run=tiny_run(directory)
            self.addCleanup(run.connector.remove)
            run.total,run.frozen_steps,run.warmup=15000,500,50
            self.assertFalse(run.phase(499))
            self.assertEqual(run.opt.param_groups[1]['lr'],0.)
            self.assertTrue(run.phase(500))
            self.assertEqual(run.opt.param_groups[0]['lr'],1e-4)
            self.assertEqual(run.opt.param_groups[1]['lr'],2e-5)
            run.phase(14999)
            self.assertAlmostEqual(run.opt.param_groups[0]['lr'],1e-5)
            self.assertAlmostEqual(run.opt.param_groups[1]['lr'],2e-6)
            run.plan['incremental_cache']=directory
            run.banks=SimpleNamespace(cache=SimpleNamespace(lookup={'a':0,'b':0}),identity='fixed')
            run.validation=[None]*1000
            with self.assertRaisesRegex(RuntimeError,'eligible spatial'):
                run.publish_cache_completion(1)
            run.publish_cache_completion(2)
            self.assertFalse((Path(directory)/'READY.json').exists())
            record=json.loads((Path(directory)/'BOUNDED_CACHE.json').read_text())
            self.assertEqual(record['cached_questions'],2)
            self.assertTrue(record['remaining_questions_computed_on_demand'])
            self.assertEqual(run.cache_parity_key(),'teacher_cached_spatial_parity')

    def test_fusion_cannot_silently_reuse_an_interleaving_plan(self):
        for plan in ({'connector_design':'unknown'},
                     {'connector_design':'fusion'},
                     {'connector_design':'fusion','no_fusion':True,'protocol':{'relation_tokens':0,'rel_mode':'fusion'}}):
            with self.assertRaises(ValueError):
                trainer.Run(plan,None,'pilot',0)


if __name__ == '__main__':
    unittest.main()
