"""Reader/KV interfaces for the shared cached candidate-scoring trainer.

Only the connector is registered here. The frozen VLM and its separately saved
LoRA remain outside this state dict and the connector optimizer group.
"""
from contextlib import contextmanager

import torch
from torch import nn

from pgmvlm.extensions.internvl_connectors import install


class CachedReaderMemory(nn.Module):
    def __init__(self, backbone, design, layer_index=8, width=256, heads=8, cap=.1):
        super().__init__()
        if design not in ('reader','kv_memory'):
            raise ValueError('Expected reader or kv_memory')
        controller=install(backbone.model,design,layer_index=layer_index,width=width,
                           heads=heads,cap=cap,trainable_lora=True,register_module=False)
        object.__setattr__(self,'controller',controller)
        self.core=controller.module
        self.branch_off=False
        controller.set_enabled(False)

    @contextmanager
    def question(self, bank, rel_mask=None):
        if rel_mask is not None:
            raise ValueError('Reader/KV use the native image span, not relation placeholders')
        if (bank.ndim!=3 or tuple(bank.shape[1:])!=(9,32) or bank.requires_grad
                or bank.dtype!=torch.float32 or not bool(torch.isfinite(bank).all())):
            raise ValueError('Expected finite detached FP32 [candidates,9,32] relations')
        if self.controller.bank is not None:
            raise RuntimeError('Nested/stale relation context')
        self.controller.set_enabled(not self.branch_off)
        try:
            with self.controller.question(bank):
                yield self
        finally:
            self.controller.set_enabled(False)

    def remove(self):
        self.controller.remove()
