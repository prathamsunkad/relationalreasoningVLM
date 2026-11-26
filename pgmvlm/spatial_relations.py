"""Spatial features from the unchanged shared Slot Abstractor reference.

The panel-mean cache used by interleaving discards slot locations. Fusion needs
the unpooled symbols and the *softmax-over-slots* assignment at each pixel. The
shared encoder only returns assignments normalized over pixels, so read-only
hooks recover its final soft assignment from Q/K and check it against that
returned tensor. No weights, forward outputs or random draws are changed.
"""
from contextlib import contextmanager
from dataclasses import dataclass
import math

import torch

from pgmvlm.pretrained_relations import FrozenRelations, pool_relations


@contextmanager
def capture_slot_masks(module):
    """Capture one detached B x slots x pixels mask per reference forward.

    Fail closed if the supplied teacher changes its normalization or iteration
    contract. These are attention masks, not autoencoder reconstruction masks.
    Hooks are removed even if extraction or a parity assertion fails.
    """
    masks, current, handles = [], {}, []

    def begin(m, args):
        current.clear()
        current.update(q_calls=0, k_calls=0)

    def queries(m, args, out):
        current['q'] = out.detach()
        current['q_calls'] += 1

    def keys(m, args, out):
        current['k'] = out.detach()
        current['k_calls'] += 1

    def finish(m, args, out):
        if current.get('q_calls') != m.iters or current.get('k_calls') != 1:
            raise ValueError('Unexpected reference slot-attention call sequence')
        q, k = current['q'], current['k']
        if q.dtype != torch.float32 or k.dtype != torch.float32:
            raise ValueError('Spatial teacher extraction requires FP32 Q/K')
        soft = (torch.einsum('bid,bjd->bij', q, k) * m.scale).softmax(dim=1) + m.eps
        if not isinstance(out, (tuple, list)) or len(out) != 4:
            raise ValueError('Unexpected reference slot-attention output')
        # Repeating the reference arithmetic must reproduce its actual weights,
        # not merely yield masks that look normalized.
        torch.testing.assert_close(soft / soft.sum(-1, keepdim=True), out[3], rtol=0, atol=0)
        if not torch.isfinite(soft).all():
            raise ValueError('Nonfinite reference spatial assignments')
        masks.append(soft.detach())

    try:
        handles.append(module.register_forward_pre_hook(begin))
        handles.append(module.to_q.register_forward_hook(queries))
        handles.append(module.to_k.register_forward_hook(keys))
        handles.append(module.register_forward_hook(finish))
        yield masks
    finally:
        for handle in handles:
            handle.remove()


@dataclass(frozen=True)
class SpatialRelations:
    """Ephemeral FP32 features; sample to native tokens before caching.

    bank: CPU 1 x 8 x 9 x 32, identical to the interleaving feature contract.
    states: device 8 x 9 x 16 x 32, candidate/panel/slot/symbol axes.
    masks: device 16 x 16 x P x P, original panel/slot/pixel axes. Original
    panels 0..7 are context; 8..15 are candidates. Do not persist these large
    masks per question or substitute the pooled bank for the spatial states.
    """
    bank: torch.Tensor
    states: torch.Tensor
    masks: torch.Tensor


class FrozenSpatialRelations(FrozenRelations):
    @torch.no_grad()
    def extract_spatial(self, image, identifier, seed=20261123, verify=False,
                        expected_bank=None):
        states = []
        handle = self.scorer.abstractors.abstractor.register_forward_hook(
            lambda m, args, out: states.append(out.detach().clone()))
        try:
            with capture_slot_masks(self.encoder.slot_attention) as masks:
                # This also runs the established reference, score reconstruction,
                # deterministic seeding and candidate-permutation checks.
                with torch.autocast(device_type=self.device.type, enabled=False):
                    bank = super().extract(image, identifier, seed, verify)
        finally:
            handle.remove()
        if len(masks) != (32 if verify else 16) or len(states) != (16 if verify else 8):
            raise ValueError('Unexpected teacher panel/candidate extraction order')
        if verify:
            for fast, reference in zip(masks[::2], masks[1::2]):
                torch.testing.assert_close(fast, reference, rtol=0, atol=0)
            masks = masks[::2]
        original = torch.stack(states[:8], 1)
        torch.testing.assert_close(pool_relations(original).cpu(), bank, rtol=0, atol=0)
        if expected_bank is not None:
            torch.testing.assert_close(bank, expected_bank.detach().cpu(), rtol=1e-5, atol=1e-5)
        mask = torch.cat(masks, 0)
        side = math.isqrt(mask.shape[-1])
        if (mask.ndim != 3 or tuple(mask.shape[:2]) != (16, 16)
                or side * side != mask.shape[-1]):
            raise ValueError('Expected sixteen square spatial slot masks per panel')
        if (original.dtype != torch.float32 or mask.dtype != torch.float32
                or not torch.isfinite(original).all()):
            raise ValueError('Expected finite FP32 teacher symbols and masks')
        return SpatialRelations(bank, original[0].reshape(8, 9, 16, 32),
                                mask.reshape(16, 16, side, side))
