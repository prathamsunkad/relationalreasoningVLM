"""Spatial fusion parity with the teammate code and native tiny InternVL."""
import copy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'relational'))
from cached_fusion import CachedFusion, sample_panel_relations
from relvlm import RelationalVLM
from test_internvl_connectors import fixture
from test_cached_interleave import train_lora, optimizer, score


def setup():
    model, batch, _ = fixture()
    base = model.get_base_model()
    bb = SimpleNamespace(model=base, family='internvl', d_llm=32,
                         merged_module=base.model.multi_modal_projector)
    # One small panel covers one of the four native tokens: the remaining three
    # exercise the no-change guarantee outside panels.
    boxes = torch.tensor([[0., 0., .45, .45]])
    states = torch.randn(8, 1, 2, 32)
    masks = torch.randn(8, 1, 2, 5, 5).softmax(2)
    pairs = [sample_panel_relations(s, m, boxes, (2, 2)) for s, m in zip(states, masks)]
    features = torch.stack([p[0] for p in pairs])
    inside = torch.stack([p[1] >= 0 for p in pairs])
    return model, batch, bb, states, masks, boxes, features, inside


class CachedFusionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.use_deterministic_algorithms(True)

    def test_exact_repository_spatial_fusion_and_disabled_native_path(self):
        model, batch, bb, states, masks, boxes, features, inside = setup()
        seen = []
        hook = bb.merged_module.register_forward_hook(lambda m, a, out: seen.append(out.detach().clone()))
        self.addCleanup(hook.remove)
        with torch.no_grad():
            native_scores = score(model, batch)
        native = seen.pop()
        connector = CachedFusion(bb)
        self.addCleanup(connector.remove)
        reference = SimpleNamespace(
            _res={'s': states.flatten(1, 2), 'counts': [1] * 8, 'K': 2,
                  'attn': masks.flatten(0, 1).flatten(2)},
            _ctx={'grids': [((4, 4), (2, 2))] * 8, 'boxes': [boxes] * 8},
            P=5, fuse_proj=copy.deepcopy(connector.fuse_proj), lam=lambda: connector.lam())
        expected = torch.stack(RelationalVLM._fuse(reference, list(native)))
        actual = []
        hook2 = bb.merged_module.register_forward_hook(lambda m, a, out: actual.append(out.detach().clone()))
        self.addCleanup(hook2.remove)
        with torch.no_grad(), connector.question(features, inside):
            fused_scores = score(model, batch)
        torch.testing.assert_close(actual[-1], expected, rtol=0, atol=0)
        torch.testing.assert_close(actual[-1][~inside], native[~inside], rtol=0, atol=0)
        self.assertGreater(float((native_scores - fused_scores).abs().max()), 0.)
        connector.branch_off = True
        with torch.no_grad(), connector.question(features, inside):
            torch.testing.assert_close(score(model, batch), native_scores, rtol=0, atol=0)
        connector.branch_off = False
        with self.assertRaisesRegex(RuntimeError, 'deliberate'):
            with connector.question(features, inside):
                raise RuntimeError('deliberate')
        with torch.no_grad():
            torch.testing.assert_close(score(model, batch), native_scores, rtol=0, atol=0)

    def test_frozen_integrity_joint_updates_permutation_and_replay(self):
        model, batch, bb, _, _, _, features, inside = setup()
        train_lora(model)
        frozen = {n: p.detach().clone() for n, p in model.named_parameters() if not p.requires_grad}
        connector = CachedFusion(bb)
        self.addCleanup(connector.remove)
        opt = optimizer(model, connector)
        def step():
            model.train(); connector.train(); opt.zero_grad(set_to_none=True)
            with connector.question(features, inside):
                loss = F.cross_entropy(score(model, batch), batch['targets'])
                loss.backward()
            opt.step()
            return loss.detach()
        for _ in range(3):
            self.assertTrue(torch.isfinite(step()))
        for name, p in connector.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertGreater(float(p.grad.abs().sum()), 0., name)
        for name, p in model.named_parameters():
            if name in frozen:
                self.assertIsNone(p.grad)
                torch.testing.assert_close(p, frozen[name], rtol=0, atol=0)
        model.eval(); connector.eval()
        with torch.no_grad(), connector.question(features, inside):
            original = score(model, batch)
        order = torch.tensor([6, 2, 0, 7, 3, 5, 1, 4])
        permuted = {k: v[order] if k != 'targets' else v for k, v in batch.items()}
        with torch.no_grad(), connector.question(features[order], inside[order]):
            torch.testing.assert_close(score(model, permuted), original[:, order], rtol=1e-5, atol=1e-6)
        saved = copy.deepcopy((model.state_dict(), connector.state_dict(), opt.state_dict(), torch.get_rng_state()))
        expected_loss = step()
        expected = copy.deepcopy((model.state_dict(), connector.state_dict(), torch.get_rng_state()))
        model.load_state_dict(saved[0]); connector.load_state_dict(saved[1]); opt.load_state_dict(saved[2]); torch.set_rng_state(saved[3])
        torch.testing.assert_close(step(), expected_loss, rtol=0, atol=0)
        for actual, target in zip((model.state_dict(), connector.state_dict()), expected[:2]):
            for k in actual:
                torch.testing.assert_close(actual[k], target[k], rtol=0, atol=0)
        torch.testing.assert_close(torch.get_rng_state(), expected[2], rtol=0, atol=0)

    def test_invalid_masks_geometry_and_pooled_bank_are_rejected(self):
        model, batch, bb, states, masks, boxes, features, inside = setup()
        spatially_normalized = masks / masks.sum((-1, -2), keepdim=True)
        with self.assertRaisesRegex(ValueError, 'normalized over slots'):
            sample_panel_relations(states[0], spatially_normalized[0], boxes, (2, 2))
        connector = CachedFusion(bb)
        self.addCleanup(connector.remove)
        with self.assertRaisesRegex(ValueError, 'does not match'):
            with connector.question(torch.randn(8, 9, 32), torch.ones(8, 9, dtype=torch.bool)):
                score(model, batch)
        with self.assertRaises(ValueError):
            with connector.question(features.requires_grad_(), inside):
                pass
        self.assertIsNone(connector._ctx)

    def test_tile_coordinates_match_sampling_the_same_full_image_centres(self):
        _, _, _, states, masks, boxes, _, _ = setup()
        full, owners = sample_panel_relations(states[0], masks[0], boxes, (4, 4))
        tile, tile_owners = sample_panel_relations(states[0], masks[0], boxes, (2, 2), [0., 0., .5, .5])
        selected = torch.tensor([0, 1, 4, 5])
        torch.testing.assert_close(tile, full[selected], rtol=0, atol=0)
        torch.testing.assert_close(tile_owners, owners[selected], rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
