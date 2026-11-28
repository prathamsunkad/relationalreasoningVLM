"""Exercise the actual production loop across a cap and interrupted validation."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch, Mock

import torch

from pgmvlm.execution_limits import completion_status, effective_update_limit
from tools import train_distributed_interleave as trainer


class ExecutionLimitTests(unittest.TestCase):
    def test_limits_and_completion_meaning(self):
        self.assertEqual(effective_update_limit(15000,6000),6000)
        for cap in (0,15001,True,'6000'):
            with self.assertRaises(ValueError):effective_update_limit(15000,cap)
        progress=dict(update=6000,pending_validation=False,early_stopped=False)
        self.assertEqual(completion_status(progress,15000,6000),dict(
            complete=True,full_pass_complete=False,update_cap_reached=True,stop_reason='update_cap'))
        progress['pending_validation']=True
        self.assertFalse(completion_status(progress,15000,6000)['complete'])

    def test_production_loop_stops_exactly_and_finishes_pending_validation_on_resume(self):
        with TemporaryDirectory() as directory:
            out=Path(directory);pilot=out/'pilot';pilot.mkdir()
            plan=dict(pilot_output=str(pilot))
            (pilot/'summary.json').write_text(json.dumps(dict(passed=True,plan_sha256=trainer.contract(plan))))
            frozen=torch.nn.Parameter(torch.tensor([1.]),requires_grad=False)
            progress=dict(update=5998,examples=5998*16,best_loss=2.,best_checkpoint=None,
                          early_stopped=False,pending_validation=False)
            runner=SimpleNamespace(
                total=15000,world=2,device=torch.device('cpu'),out=out,
                progress=progress,frozen=[('fixed',frozen)],
                frozen_hash=trainer.tensor_digest([('fixed',frozen)]),
                teacher=None,banks=SimpleNamespace(extracted=0,committed_count=lambda:0),
                control=False,assert_synchronized=Mock(),assert_teacher_frozen=Mock(),
                save=Mock(return_value={'directory':'fake-checkpoint'}),restore=Mock(),
                stopped=Mock(return_value=False),publish_cache_completion=Mock(),
                stopper=SimpleNamespace(update=Mock(return_value={'stop':False})))
            steps=[]
            def step(update,verify_serial=False):
                steps.append(update)
                return dict(update=update+1,examples=(update+1)*16,loss=1.,accuracy=.5)
            runner.step=step
            runner.evaluate=Mock(return_value=dict(update=6000,count=500,expected=1000,
                complete=False,loss=1.,accuracy=.5,predictions=[]))
            with patch.object(trainer,'DistributedRun',return_value=runner), \
                    patch.object(trainer,'require_headroom'), \
                    patch.object(trainer,'stop_vote',side_effect=lambda value,device:bool(value)), \
                    patch.object(trainer.dist,'get_rank',return_value=0), \
                    patch.object(trainer.dist,'barrier'),patch.object(trainer.dist,'all_reduce'), \
                    patch.object(trainer.torch.cuda,'max_memory_allocated',return_value=0):
                self.assertFalse(trainer.run(plan,out,'train',3600,False,max_updates=6000))
                self.assertEqual(steps,[5998,5999])
                self.assertEqual(runner.total,15000) # LR horizon stays unchanged.
                self.assertTrue(progress['pending_validation'])
                self.assertEqual(json.loads((out/'summary.json').read_text())['stop_reason'],'allocation_boundary')
                runner.evaluate.return_value.update(count=1000,complete=True)
                self.assertTrue(trainer.run(plan,out,'train',3600,True,max_updates=6000))
                self.assertEqual(steps,[5998,5999]) # No extra optimizer step on resume.
                runner.restore.assert_called_once()
                self.assertFalse(progress['pending_validation'])
                summary=json.loads((out/'summary.json').read_text())
                self.assertEqual(summary['stop_reason'],'update_cap')
                self.assertTrue(summary['complete'])
                self.assertFalse(summary['full_pass_complete'])
                self.assertEqual(summary['execution_max_updates'],6000)
                runner.publish_cache_completion.assert_not_called()
                runner.stopper.update.assert_called_once()

    def test_pilot_cannot_be_capped(self):
        with patch.object(trainer.dist,'get_rank',return_value=0):
            with self.assertRaisesRegex(ValueError,'correctness pilots'):
                trainer.run({},Path('/unused'),'pilot',3600,False,max_updates=1)
