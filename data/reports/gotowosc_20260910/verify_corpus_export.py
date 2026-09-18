"""Read-only, exhaustive comparison of the retained export with the live collection."""
from pathlib import Path
from datetime import datetime, timezone
import gzip, hashlib, json, time, urllib.request
import numpy as np
import yaml

ROOT = Path.cwd()
EXPORT = ROOT / 'data/index/eksport'
OUTPUT = ROOT / 'data/reports/gotowosc_20260910/weryfikacja_eksportu_korpusu.json'
started = time.monotonic()
manifest_path = EXPORT / 'manifest.json'
manifest_bytes = manifest_path.read_bytes()
manifest = json.loads(manifest_bytes)
config = yaml.safe_load(Path('config/indeks.yaml').read_text())
retrieval = yaml.safe_load(Path('config/wyszukiwanie.yaml').read_text())
assert config['serwer'] == retrieval['serwer'] and config['kolekcja'] == retrieval['kolekcja'] == manifest['kolekcja']
assert config['wymiar'] == manifest['wymiar'] and manifest['typ'] == 'float32'
assert manifest['id_ciagle'] and manifest['id_max'] - manifest['id_min'] + 1 == manifest['punktow']

def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()

opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
base = config['serwer'].rstrip('/')
collection_path = '/collections/' + config['kolekcja']

def request(path, payload=None):
    request = urllib.request.Request(base + path,
        data=None if payload is None else json.dumps(payload).encode(),
        headers={'Content-Type': 'application/json'})
    with opener.open(request, timeout=60) as response:
        return json.load(response)

version = request('/')['version']
info_before = request(collection_path)['result']
count_before = request(collection_path + '/points/count', {'exact': True})['result']['count']
assert count_before == manifest['punktow']
assert info_before['config']['params']['vectors']['size'] == config['wymiar']
assert info_before['config']['params']['vectors']['distance'] == config['miara']
assert all(info_before['config']['hnsw_config'][k] == v for k,v in config['hnsw'].items())
vectors = np.load(EXPORT / 'wektory.npy', mmap_mode='r', allow_pickle=False)
assert vectors.dtype == np.dtype('float32') and vectors.shape == (manifest['punktow'], manifest['wymiar'])
vector_digest = hashlib.sha256(memoryview(vectors).cast('B')).hexdigest()
assert vector_digest == manifest['wektory_sha256']
file_checksums = {p.name: sha(p) for p in [manifest_path, EXPORT/'wektory.npy', EXPORT/'ladunki.jsonl.gz']}
print('Export vector checksum and server metadata verified; comparing all payloads and vectors.', flush=True)

payload_digest, server_vector_digest = hashlib.sha256(), hashlib.sha256()
seen = 0
next_offset = None
with gzip.open(EXPORT / 'ladunki.jsonl.gz', 'rt', encoding='utf-8') as payloads:
    while True:
        query = {'limit': 500, 'with_payload': True, 'with_vector': True}
        if next_offset is not None:
            query['offset'] = next_offset
        page = request(collection_path + '/points/scroll', query)['result']
        points = page['points']
        if not points:
            break
        matrix = np.asarray([point['vector'] for point in points], dtype=np.float32)
        assert matrix.shape == (len(points), manifest['wymiar'])
        assert np.array_equal(matrix, vectors[seen:seen+len(points)]), f'Vector mismatch after {seen} points'
        server_vector_digest.update(matrix.tobytes())
        for point in points:
            assert type(point['id']) is int and point['id'] == manifest['id_min'] + seen
            line = next(payloads)
            text = line.removesuffix('\n')
            payload_digest.update(text.encode('utf-8'))
            assert json.loads(text) == point['payload'], f'Payload mismatch at {point["id"]}'
            seen += 1
        if seen % 10000 == 0:
            print(f'Verified {seen}/{manifest["punktow"]} complete points', flush=True)
        next_offset = page['next_page_offset']
        if next_offset is None:
            break
    assert next(payloads, None) is None, 'Additional payload rows'
assert seen == manifest['punktow']
assert payload_digest.hexdigest() == manifest['suma_ladunkow_sha256']
assert server_vector_digest.hexdigest() == vector_digest
count_after = request(collection_path + '/points/count', {'exact': True})['result']['count']
info_after = request(collection_path)['result']
assert count_after == count_before
assert info_after['config'] == info_before['config']
assert all(sha(EXPORT/name) == digest for name,digest in file_checksums.items()), 'Export changed during read'
result = {
    'verified_at_utc': datetime.now(timezone.utc).isoformat(), 'elapsed_seconds': time.monotonic()-started,
    'status': 'verified', 'method': 'all_export_rows_vs_server_scroll_no_sampling',
    'limitation': 'Read-only comparison without a server snapshot lock; no writes were performed by this verification.',
    'source_script_sha256': sha(__file__), 'export_path': str(EXPORT.relative_to(ROOT)),
    'manifest_sha256': file_checksums['manifest.json'], 'version': 'qdrant-export-'+file_checksums['manifest.json'][:12],
    'file_sha256': file_checksums, 'manifest': manifest,
    'server': base, 'server_version': version, 'collection': config['kolekcja'],
    'points_before': count_before, 'points_after': count_after,
    'points_verified': seen, 'exact_float32_vectors': True, 'exact_payload_objects': True,
    'payload_content_sha256': payload_digest.hexdigest(), 'server_vectors_sha256': server_vector_digest.hexdigest(),
    'hnsw': info_after['config']['hnsw_config'], 'status_before': info_before['status'], 'status_after': info_after['status'],
    'config_sha256': {name: sha(name) for name in ['config/indeks.yaml','config/wyszukiwanie.yaml']}}
OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
print(json.dumps({k:result[k] for k in ['status','version','manifest_sha256','points_verified','elapsed_seconds']}, ensure_ascii=False))
