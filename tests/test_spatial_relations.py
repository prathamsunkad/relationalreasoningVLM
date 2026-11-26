"""Spatial extraction parity with the actual external shared teacher source.

Set PGM_REFERENCE_SOURCE to the shared package's pgm/slot_abstractor_pgm.py.
CPU tests use its actual modules at reduced resolution/depth and random weights;
production-weight/full-resolution parity remains a required GPU pilot gate.
"""
import importlib.util
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'relational'))
from cached_fusion import sample_completed_matrices
from pgmvlm.pretrained_relations import FrozenRelations
from pgmvlm.spatial_relations import FrozenSpatialRelations, SpatialRelations, capture_slot_masks


def reference_teacher():
    path = Path(os.environ['PGM_REFERENCE_SOURCE'])
    previous = sys.modules.pop('util', None)
    sys.path.insert(0, str(path.parent))
    try:
        spec = importlib.util.spec_from_file_location('_test_spatial_reference', path)
        source = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(source)
    finally:
        sys.path.pop(0)
        sys.modules.pop('util', None)
        if previous is not None:
            sys.modules['util'] = previous

    def cpu_grid(resolution):
        ranges = [np.linspace(0., 1., num=n) for n in resolution]
        grid = np.stack(np.meshgrid(*ranges, indexing='ij'), axis=-1)[None].astype(np.float32)
        return torch.from_numpy(np.concatenate([grid, 1. - grid], axis=-1))

    source.build_grid = cpu_grid
    teacher = FrozenSpatialRelations.__new__(FrozenSpatialRelations)
    teacher.device = torch.device('cpu')
    teacher.encoder = source.SlotAttentionAutoEncoder((8, 8), 16, 3, 32).eval().requires_grad_(False)
    teacher.scorer = source.scoring_model(SimpleNamespace(apply_context_norm=True), 32, 2, 2, 64, 16)
    teacher.scorer.eval().requires_grad_(False)
    teacher.parity_verified = False
    panels = torch.randn(16, 1, 8, 8)
    teacher.panels = lambda image: panels.clone()
    return teacher


@unittest.skipUnless(os.environ.get('PGM_REFERENCE_SOURCE'), 'Set PGM_REFERENCE_SOURCE for external teacher parity')
class ReferenceSpatialTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.use_deterministic_algorithms(True)

    def test_reference_outputs_weights_and_rng_are_unchanged(self):
        teacher = reference_teacher()
        frozen = [p.detach().clone() for m in (teacher.encoder, teacher.scorer) for p in m.parameters()]
        before = torch.get_rng_state().clone()
        expected = FrozenRelations.extract(teacher, None, 'example', verify=True)
        torch.testing.assert_close(before, torch.get_rng_state(), rtol=0, atol=0)
        result = teacher.extract_spatial(None, 'example', verify=True, expected_bank=expected)
        torch.testing.assert_close(before, torch.get_rng_state(), rtol=0, atol=0)
        torch.testing.assert_close(result.bank, expected, rtol=0, atol=0)
        self.assertEqual(result.states.shape, (8, 9, 16, 32))
        self.assertEqual(result.masks.shape, (16, 16, 8, 8))
        torch.testing.assert_close(result.masks.sum(1), torch.ones(16, 8, 8), rtol=1e-5, atol=1e-5)
        # These must NOT be the spatially normalized slot-mean weights.
        self.assertGreater(float((result.masks.sum((-1, -2)) - 1.).abs().max()), 1.)
        repeated = teacher.extract_spatial(None, 'example', verify=False)
        for key in ('bank', 'states', 'masks'):
            torch.testing.assert_close(getattr(result, key), getattr(repeated, key), rtol=0, atol=0)
            self.assertFalse(getattr(result, key).requires_grad)
        for old, p in zip(frozen, (p for m in (teacher.encoder, teacher.scorer) for p in m.parameters())):
            torch.testing.assert_close(old, p, rtol=0, atol=0)
            self.assertIsNone(p.grad)
        self.assertFalse(teacher.encoder.slot_attention._forward_hooks)
        self.assertFalse(teacher.scorer.abstractors.abstractor._forward_hooks)

    def test_parity_failure_removes_all_hooks(self):
        teacher = reference_teacher()
        attention = teacher.encoder.slot_attention
        # Perturb only the returned spatially normalized weights: the mask
        # capture must notice rather than silently publishing a wrong cache.
        bad = attention.register_forward_hook(lambda m, a, out: (*out[:3], out[3] + .1))
        try:
            with self.assertRaises(AssertionError):
                teacher.extract_spatial(None, 'bad', verify=True)
        finally:
            bad.remove()
        for module in (attention, attention.to_q, attention.to_k, teacher.scorer.abstractors.abstractor):
            self.assertFalse(module._forward_hooks)
            self.assertFalse(module._forward_pre_hooks)

    def test_exception_during_forward_removes_capture_hooks(self):
        attention = reference_teacher().encoder.slot_attention
        with self.assertRaisesRegex(RuntimeError, 'interrupted'):
            with capture_slot_masks(attention):
                raise RuntimeError('interrupted')
        for module in (attention, attention.to_q, attention.to_k):
            self.assertFalse(module._forward_hooks)
            self.assertFalse(module._forward_pre_hooks)


class SpatialCandidateTests(unittest.TestCase):
    def test_candidate_masks_follow_candidate_permutation(self):
        torch.manual_seed(81)
        states = torch.randn(8, 9, 16, 32)
        masks = torch.randn(16, 16, 4, 4).softmax(1)
        bank = states.mean(2)[None]
        boxes = torch.tensor([[c / 3., r / 3., (c + 1) / 3., (r + 1) / 3.]
                              for r in range(3) for c in range(3)])
        original, inside = sample_completed_matrices(SpatialRelations(bank, states, masks), boxes, (6, 6))
        order = [6, 1, 0, 4, 3, 7, 5, 2]
        permuted = SpatialRelations(bank[:, order], states[order], masks[list(range(8)) + [8 + i for i in order]])
        actual, actual_inside = sample_completed_matrices(permuted, boxes, (6, 6))
        torch.testing.assert_close(actual, original[order], rtol=0, atol=0)
        torch.testing.assert_close(actual_inside, inside[order], rtol=0, atol=0)
        with self.assertRaises(ValueError):
            sample_completed_matrices(SpatialRelations(bank, states[:, :8], masks), boxes, (6, 6))


if __name__ == '__main__':
    unittest.main()
