"""Shared 32x32 pre-projection FPN cache for Phase I.5."""
from __future__ import annotations
import hashlib, json
from pathlib import Path
import numpy as np

def file_sha256(path: Path) -> str:
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1<<20), b''): h.update(block)
    return h.hexdigest()

def cache_metadata(checkpoint, dataset_revision, rows, shapes, precision='float16'):
    return {
        'checkpoint': str(checkpoint), 'checkpoint_sha256': file_sha256(Path(checkpoint)),
        'dataset_revision': dataset_revision, 'precision': precision,
        'rows': [[r['split'],r['patient_id'],r['view'],r['phase'],r['frame_index']] for r in rows],
        'shapes': {k:list(v) for k,v in shapes.items()},
    }

def write_metadata(cache_dir: Path, metadata: dict):
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir/'cache_metadata.json').write_text(json.dumps(metadata, indent=2))

def validate_cache(cache_dir: Path, metadata: dict) -> bool:
    p=cache_dir/'cache_metadata.json'
    if not p.exists() or json.loads(p.read_text()) != metadata: return False
    for name,shape in metadata['shapes'].items():
        path=cache_dir/f'{name}.npy'
        if not path.exists() or path.stat().st_size < int(np.prod(shape))*np.dtype(metadata['precision']).itemsize: return False
    return True
