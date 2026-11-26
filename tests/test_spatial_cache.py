"""Bounded spatial caching cannot change the data pool or historical cache."""
import pytest
import torch

from pgmvlm.checkpoints import sha256
from pgmvlm.incremental_relations import CacheCapacityError, IncrementalRelations
from pgmvlm.spatial_cache import BoundedSpatialRelations
from pgmvlm.storage import StorageHeadroomError


ROWS = [dict(id=f'q{i}', image=f'{i}.png') for i in range(12)]


def feature(key):
    return torch.full((1, 8, 4, 32), float(key[1:]))


@pytest.fixture
def make_cache(tmp_path):
    calls, guards = [], []
    def extract(key):
        calls.append(key)
        return feature(key)
    def headroom(path, **kwargs):
        guards.append(kwargs)
    def make(**overrides):
        args = dict(root=tmp_path / 'spatial', contract={'teacher': 'fixed', 'processor': 'native'},
                    original_rows=ROWS, extract=extract, validation_ids={'q11'}, merged_grid=(2, 2),
                    max_cached_questions=4, max_storage_bytes=3 * 1024**2,
                    chunk_size=2, capacity=1, headroom=headroom)
        args.update(overrides)
        return BoundedSpatialRelations(**args)
    make.calls, make.guards = calls, guards
    return make


def test_prefix_and_validation_persist_but_all_other_questions_still_train(make_cache):
    cache = make_cache()
    assert set(cache.cache.lookup) == {'q0', 'q1', 'q2', 'q11'}
    for row in ROWS:
        torch.testing.assert_close(cache[row['id']], feature(row['id']), rtol=0, atol=0)
    cache.flush()
    assert cache.extracted == 12 and cache.committed_count() == 4
    assert set(make_cache.calls) == {r['id'] for r in ROWS}
    footprint = sum(p.stat().st_size for p in cache.root.rglob('*') if p.is_file())
    assert footprint < 3 * 1024**2
    assert len(list(cache.root.rglob('block-*.pt'))) == 2
    reopened = make_cache()
    for key in ('q0', 'q1', 'q2', 'q11'):
        reopened[key].fill_(999)
        torch.testing.assert_close(reopened[key], feature(key), rtol=0, atol=0)
    assert len(make_cache.calls) == 12
    reopened['q9']; reopened['q9']
    assert make_cache.calls[-2:] == ['q9', 'q9']
    assert reopened.extracted == 2
    assert all(r['reserve_bytes'] > 8 * 1024**3 and r['reserve_files'] == 300 for r in make_cache.guards)


def test_same_shard_writers_merge_and_read_committed_features(make_cache):
    one, two = make_cache(), make_cache()
    one['q0']; two['q1']
    one.flush(); two.flush()
    resumed = make_cache(extract=lambda _: pytest.fail('Lost a published spatial feature'))
    torch.testing.assert_close(resumed['q0'], feature('q0'))
    torch.testing.assert_close(resumed['q1'], feature('q1'))
    assert resumed.committed_count() == 2


@pytest.mark.parametrize('change', ['teacher', 'geometry', 'validation', 'uncached_image', 'order', 'limit'])
def test_contract_covers_uncached_rows_and_native_geometry(make_cache, change):
    cache = make_cache()
    cache['q0']; cache.flush()
    before = {str(p.relative_to(cache.root)): sha256(p) for p in cache.root.rglob('*') if p.is_file()}
    override = {}
    if change == 'teacher': override['contract'] = {'teacher': 'different', 'processor': 'native'}
    if change == 'geometry': override['merged_grid'] = (1, 4)
    if change == 'validation': override['validation_ids'] = {'q10'}
    if change == 'uncached_image':
        override['original_rows'] = [dict(r, image='changed.png') if r['id'] == 'q9' else r for r in ROWS]
    if change == 'order': override['original_rows'] = list(reversed(ROWS))
    if change == 'limit': override['max_storage_bytes'] = 4 * 1024**2
    with pytest.raises(ValueError, match='(manifest/identity changed|contract changed)'):
        make_cache(**override)
    assert before == {str(p.relative_to(cache.root)): sha256(p) for p in cache.root.rglob('*') if p.is_file()}


def test_corruption_unknown_ids_and_old_pooled_features_fail_closed(make_cache):
    cache = make_cache()
    cache['q0']; cache.flush()
    path = next(cache.root.rglob('block-*.pt'))
    with path.open('ab') as stream: stream.write(b'corrupt')
    resumed = make_cache(extract=lambda _: pytest.fail('Invalid cache triggered teacher fallback'))
    with pytest.raises(ValueError, match='checksum mismatch'): resumed['q0']
    with pytest.raises(KeyError): resumed['unknown']
    wrong = make_cache(extract=lambda _: torch.ones(1, 8, 9, 32))
    with pytest.raises(ValueError, match='teacher feature'): wrong['q9']


def test_storage_guard_rejects_publication_without_losing_previous_commit(make_cache):
    cache = make_cache()
    cache['q0']; cache.flush()
    before = {p.name: sha256(p) for p in (cache.root / 'features').iterdir()}
    cache['q1']
    def full(*args, **kwargs): raise StorageHeadroomError('quota headroom')
    cache.cache.headroom = full
    with pytest.raises(StorageHeadroomError): cache.flush()
    assert before == {p.name: sha256(p) for p in (cache.root / 'features').iterdir()}
    torch.testing.assert_close(make_cache()['q0'], feature('q0'))


def test_exact_byte_guard_preserves_prior_generation(tmp_path):
    cache = IncrementalRelations(tmp_path / 'exact', 'fixed', ROWS, None, set(),
        lambda _: torch.ones(1, 8, 9, 32), chunk_size=2, max_storage_bytes=20000,
        headroom=lambda *args, **kwargs: None)
    cache['q0']; cache.flush()
    before = {p.name: sha256(p) for p in cache.root.iterdir()}
    cache['q1']
    with pytest.raises(CacheCapacityError): cache.flush()
    assert before == {p.name: sha256(p) for p in cache.root.iterdir()}
    assert sum(p.stat().st_size for p in cache.root.iterdir()) < 20000


def test_oversize_prefix_is_rejected_before_creating_files(make_cache, tmp_path):
    with pytest.raises(ValueError, match='exceeds byte allowance'):
        make_cache(merged_grid=(256, 256), max_storage_bytes=3 * 1024**2)
    assert not (tmp_path / 'spatial').exists()


def test_historical_cache_is_never_used_as_spatial_destination(make_cache, tmp_path):
    old = tmp_path / 'historical'
    old.mkdir()
    (old/'manifest.json').write_text('protected panel-mean cache')
    with pytest.raises(ValueError, match='unrelated cache'):
        make_cache(root=old)
    assert {p.name for p in old.iterdir()} == {'manifest.json'}
    assert (old/'manifest.json').read_text() == 'protected panel-mean cache'
