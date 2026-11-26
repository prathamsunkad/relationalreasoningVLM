"""The repository's spatial fusion, fed by detached external relation features.

Fusion needs a relation vector at each *native merged visual-token location*.
The existing candidate x 9 x 32 panel-mean cache cannot supply this: retain it
for interleaving/readers and generate a separate, geometry-bound spatial cache.
No teacher scores or labels are accepted by this connector.
"""
from contextlib import contextmanager
import math

import torch
from torch import nn
from torch.nn import functional as F

from relvlm import _rms, token_panel_coords


def sample_panel_relations(states, masks, boxes, merged_grid, tile_box=None):
    """Map unpooled symbols to native visual-token positions for one image/tile.

    states: panels x slots x D, masks: panels x slots x P x P (softmax over
    slots, NOT the spatially normalized weights used to extract slot means).
    boxes and optional tile_box are coordinates in the completed matrix.
    The dense-map construction and bilinear sampling match RelationalVLM._fuse.
    Returned owner=-1 means the original visual token must remain untouched.
    """
    if (states.ndim != 3 or masks.ndim != 4 or states.shape[:2] != masks.shape[:2]
            or masks.shape[-2] != masks.shape[-1] or boxes.shape != (states.shape[0], 4)
            or states.requires_grad or masks.requires_grad
            or states.dtype != torch.float32 or masks.dtype != torch.float32
            or not torch.isfinite(states).all() or not torch.isfinite(masks).all()
            or not torch.isfinite(boxes).all() or bool((masks < 0).any())):
        raise ValueError('Expected detached FP32 slot states and spatial slot masks')
    if not torch.allclose(masks.sum(1), torch.ones_like(masks[:, 0]), atol=1e-5, rtol=1e-5):
        raise ValueError('Fusion requires per-position masks normalized over slots')
    if bool((boxes[:, 2:] <= boxes[:, :2]).any()):
        raise ValueError('Invalid panel boxes')
    hm, wm = merged_grid
    if type(hm) is not int or type(wm) is not int or hm <= 0 or wm <= 0:
        raise ValueError('Invalid native merged-token grid')
    if tile_box is not None:
        tile = torch.as_tensor(tile_box, device=boxes.device, dtype=boxes.dtype)
        if (tile.shape != (4,) or not torch.isfinite(tile).all()
                or bool((tile[2:] <= tile[:2]).any())):
            raise ValueError('Invalid native tile coordinates')
        boxes = (boxes - tile[:2].repeat(2)) / (tile[2:] - tile[:2]).repeat(2)
    count, _, width = states.shape
    size = masks.shape[-1]
    relation_map = torch.einsum('ckn,ckd->cdn', masks.flatten(2), states).reshape(count, width, size, size)
    owner, local = token_panel_coords(boxes, hm, wm)
    sampled = F.grid_sample(relation_map, local[:, None], mode='bilinear', align_corners=False)[:, :, 0]
    relations = sampled.permute(0, 2, 1).gather(
        0, owner.clamp_min(0)[None, :, None].expand(1, -1, width))[0]
    return relations, owner


def sample_completed_matrices(spatial, boxes, merged_grid):
    """Eight completed matrices, each with context plus its own candidate.

    Only valid for the verified one-native-tile-per-matrix protocol. Callers
    must bind the cached grid/boxes to processor metadata and still validate
    the actual projector output shape. No answer label enters this mapping.
    """
    if (spatial.states.shape != (8, 9, 16, 32)
            or spatial.masks.shape[:2] != (16, 16)
            or boxes.shape != (9, 4)):
        raise ValueError('Expected candidate/panel/slot aligned spatial features')
    pairs = []
    for candidate, states in enumerate(spatial.states):
        panel_order = list(range(8)) + [8 + candidate]
        pairs.append(sample_panel_relations(states, spatial.masks[panel_order], boxes, merged_grid))
    return torch.stack([p[0] for p in pairs]), torch.stack([p[1] >= 0 for p in pairs])


class CachedFusion(nn.Module):
    """InternVL projector hook: lambda*v + (1-lambda)*RMS_matched(MLP(r)).

    Projection, learned lambda initialization and RMS convention are identical
    to the teammate's RelationalVLM fusion. Native images, text, positions and
    sequence length are untouched. Callers must supply tile-aligned features.
    """
    def __init__(self, backbone, input_dim=32, fuse_lambda=.9):
        super().__init__()
        if backbone.family != 'internvl' or not 0 < fuse_lambda < 1:
            raise ValueError('Requires native InternVL and 0 < fuse_lambda < 1')
        object.__setattr__(self, 'bb', backbone)
        self.input_dim, self.d = input_dim, int(backbone.d_llm)
        self.fuse_proj = nn.Sequential(nn.Linear(input_dim, self.d), nn.GELU(), nn.Linear(self.d, self.d))
        self.lambda_logit = nn.Parameter(torch.tensor(math.log(fuse_lambda / (1 - fuse_lambda))))
        self.branch_off, self._ctx = False, None
        self._handle = backbone.merged_module.register_forward_hook(self._merged_hook)

    def lam(self):
        return self.lambda_logit.sigmoid()

    def _merged_hook(self, module, args, native):
        if self._ctx is None or self.branch_off:
            return None
        relations, inside = self._ctx
        if (not isinstance(native, torch.Tensor) or native.ndim != 3
                or native.shape != (*relations.shape[:2], self.d)
                or native.device != relations.device):
            raise ValueError('Spatial cache does not match the native projector output')
        # Preserve the reference's per-image projection order as well as its
        # formula: a batched GEMM can differ from separate GEMMs by rounding.
        outputs, lam = [], self.lam()
        for visual, relation, mask in zip(native, relations, inside):
            rel = self.fuse_proj(relation)
            rel = rel / _rms(rel) * _rms(visual).detach()
            fused = lam * visual.float() + (1 - lam) * rel
            outputs.append(torch.where(mask[:, None], fused, visual.float()).to(visual.dtype))
        return torch.stack(outputs)

    @contextmanager
    def question(self, relations, inside):
        if self._ctx is not None:
            raise RuntimeError('Nested/stale fusion context')
        if (relations.ndim != 3 or relations.shape[-1] != self.input_dim
                or relations.dtype != torch.float32 or relations.requires_grad
                or not torch.isfinite(relations).all() or inside.dtype != torch.bool
                or inside.shape != relations.shape[:2] or inside.device != relations.device):
            raise ValueError('Expected detached FP32 tile/token relations and a Boolean panel mask')
        self._ctx = relations, inside
        try:
            yield self
        finally:
            self._ctx = None

    def remove(self):
        self._handle.remove()
        self._ctx = None
