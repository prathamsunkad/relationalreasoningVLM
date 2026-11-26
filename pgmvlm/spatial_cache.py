"""A separate, bounded spatial cache; all remaining questions run on demand.

Uses the existing checksummed, transactional multi-rank cache. It never reads,
overwrites or prunes the historical panel-mean cache. A fixed prefix plus all
validation IDs is eligible for persistence; eligibility is only a cache policy,
never a training-data filter. Missing features outside that set are computed
when requested. Raw80x80 slot masks are ephemeral and are not stored here.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from pgmvlm.checkpoints import atomic_json
from pgmvlm.distributed_relations import ConcurrentRelations
from pgmvlm.storage import require_headroom


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     ensure_ascii=True, allow_nan=False).encode()).hexdigest()


class BoundedSpatialRelations:
    def __init__(self, root, contract, original_rows, extract, *,
                 validation_ids, merged_grid=(16, 16), max_cached_questions=61000,
                 max_storage_bytes=20 * 1024**3, chunk_size=64, capacity=2,
                 headroom=require_headroom):
        ids = [row['id'] for row in original_rows]
        if any(not isinstance(k, str) or not k for k in ids) or len(ids) != len(set(ids)):
            raise ValueError('Spatial cache requires unique nonempty question IDs')
        self.all_ids = frozenset(ids)
        validation_ids = frozenset(validation_ids)
        if not validation_ids.issubset(self.all_ids):
            raise ValueError('Validation cache IDs are outside the full manifest')
        if (type(max_cached_questions) is not int or max_cached_questions < len(validation_ids)
                or max_cached_questions <= 0):
            raise ValueError('Spatial cache capacity must include the validation set')
        if (not isinstance(merged_grid, (tuple, list)) or len(merged_grid) != 2
                or any(type(n) is not int or n <= 0 for n in merged_grid)):
            raise ValueError('Expected a positive native merged-token grid')
        if type(max_storage_bytes) is not int or max_storage_bytes <= 0:
            raise ValueError('Expected a positive spatial cache byte allowance')
        if type(chunk_size) is not int or chunk_size <= 0:
            raise ValueError('Expected a positive spatial shard size')
        if not isinstance(contract, dict) or not contract:
            raise ValueError('Explicit teacher, preprocessing and geometry contract required')
        # Validation is reusable at every check; fill the rest with the same
        # fixed training prefix used by every connector/checkpoint experiment.
        chosen = set(validation_ids)
        for key in ids:
            if len(chosen) >= max_cached_questions:
                break
            chosen.add(key)
        rows = [row for row in original_rows if row['id'] in chosen]
        self.shape = (8, merged_grid[0] * merged_grid[1], 32)
        question_bytes = 4 * 8 * merged_grid[0] * merged_grid[1] * 32
        # Conservative metadata margin plus an extra complete shard for atomic
        # generation replacement. Publication also checks exact serialized size.
        full_bound = (len(rows) + chunk_size) * (question_bytes + 1024) + 2 * 1024**2
        if full_bound > max_storage_bytes:
            raise ValueError('Selected spatial cache prefix exceeds byte allowance; reduce cached questions')
        self.root = Path(root)
        if self.root.is_symlink():
            raise ValueError('Unsafe spatial cache root')
        allowed = {'features', '.run.lock', 'spatial-contract.json', 'BOUNDED_CACHE.json'}
        if self.root.exists() and any(p.name not in allowed for p in self.root.iterdir()):
            raise ValueError('Refusing to mix spatial features with an existing unrelated cache')
        self.manifest = dict(schema=1, contract=contract,
            full_manifest_sha256=_digest(original_rows),
            validation_ids_sha256=_digest(sorted(validation_ids)),
            cached_ids_sha256=_digest([r['id'] for r in rows]),
            total_questions=len(ids), cached_questions=len(rows),
            max_cached_questions=max_cached_questions, merged_grid=list(merged_grid),
            max_storage_bytes=max_storage_bytes, feature_shape=list(self.shape),
            chunk_size=chunk_size, dtype='float32', policy='fixed-prefix-plus-validation')
        if len(json.dumps(self.manifest, indent=2, allow_nan=False).encode()) + 1 > 1024**2:
            raise ValueError('Spatial feature contract exceeds its metadata allowance')
        self.identity = _digest(self.manifest)
        self._uncached_extracted = 0
        self._extract = extract
        def guard(path, **_):
            # Preserve checkpoint headroom while a new spatial shard coexists
            # with its prior committed generation.
            return headroom(path, reserve_bytes=8 * 1024**3 + full_bound - len(rows) * question_bytes,
                            reserve_files=300)
        guard(self.root)
        self.root.mkdir(parents=True, exist_ok=True)
        # ConcurrentRelations owns the writer lock; use that same transaction
        # for the outer manifest, avoiding separate competing locks.
        self.cache = ConcurrentRelations(self.root / 'features', self.identity, rows,
            None, set(), extract, chunk_size=chunk_size, capacity=capacity,
            feature_shape=self.shape, max_storage_bytes=max_storage_bytes - 1024**2,
            headroom=guard)
        with self.cache._transaction():
            path = self.root / 'spatial-contract.json'
            if path.exists():
                if path.is_symlink() or json.loads(path.read_text()) != self.manifest:
                    raise ValueError('Spatial cache contract changed')
            else:
                atomic_json(path, self.manifest)
        self.blocks = self.cache.blocks

    @property
    def extracted(self):
        return self.cache.extracted + self._uncached_extracted

    def __getitem__(self, key):
        if key not in self.all_ids:
            raise KeyError(key)
        if key in self.cache.lookup:
            return self.cache[key]
        value = self.cache._feature(self._extract(key))
        self._uncached_extracted += 1
        return value

    def flush(self):
        self.cache.flush()

    def committed_count(self):
        return self.cache.committed_count()
