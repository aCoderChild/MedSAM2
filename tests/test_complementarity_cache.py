import numpy as np
from pathlib import Path
from experiments.representation.complementarity_cache import write_metadata, validate_cache

def test_cache_metadata_roundtrip(tmp_path):
    ck=tmp_path/'checkpoint.pt'; ck.write_bytes(b'checkpoint')
    rows=[{'split':'train','patient_id':'patient0001','view':'2CH','phase':'ED','frame_index':0}]
    shapes={'fpn0':(1,256,32,32),'labels512':(1,512,512)}
    meta={'checkpoint':str(ck),'checkpoint_sha256':'x','dataset_revision':'r','precision':'float16','rows':[['train','patient0001','2CH','ED',0]],'shapes':{k:list(v) for k,v in shapes.items()}}
    for n,s in shapes.items(): np.lib.format.open_memmap(tmp_path/f'{n}.npy',mode='w+',dtype='float16',shape=s)
    write_metadata(tmp_path,meta)
    assert validate_cache(tmp_path,meta)
