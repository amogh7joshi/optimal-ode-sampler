"""Lossless image sets: one plain zip per set holding lossless WebP files plus manifest.json (model, control, seeds, ...). Opens with any unzip tool."""
import io
import json
import os
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

try:
    from provenance import stamp
except ImportError:  # imported without src/ on sys.path: load the sibling file directly
    import importlib.util as _ilu
    _spec = _ilu.spec_from_file_location("provenance", __import__("pathlib").Path(__file__).with_name("provenance.py"))
    _prov = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(_prov)
    stamp = _prov.stamp


def encode(img):
    b = io.BytesIO()
    Image.fromarray(img).save(b, format='WEBP', lossless=True, quality=20, method=1, exact=True)
    return b.getvalue()


def decode(blob):
    return np.asarray(Image.open(io.BytesIO(blob)).convert('RGB'))


def pack(path, imgs, manifest, workers=8, verify=True):
    """imgs: uint8 [N, H, W, 3]. Writes atomically; verify re-decodes every image and requires identical pixels."""
    with ThreadPoolExecutor(workers) as ex:
        blobs = list(ex.map(encode, imgs))
        if verify and not all(ex.map(lambda t: np.array_equal(decode(t[0]), t[1]), zip(blobs, imgs))):
            raise ValueError('lossless check failed')
    tmp = f'{path}.tmp'
    with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_STORED) as z:
        z.writestr('manifest.json', json.dumps(stamp(dict(manifest, n=len(imgs), shape=list(imgs[0].shape))), indent=1))
        for i, b in enumerate(blobs):
            z.writestr(f'{i:06d}.webp', b)
    os.replace(tmp, path)


def load(path, idx=None, workers=8):
    with zipfile.ZipFile(path) as z:
        names = sorted(n for n in z.namelist() if n.endswith('.webp'))
        blobs = [z.read(names[i]) for i in (range(len(names)) if idx is None else idx)]
    with ThreadPoolExecutor(workers) as ex:
        return np.stack(list(ex.map(decode, blobs)))
