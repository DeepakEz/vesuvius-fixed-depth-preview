#!/usr/bin/env python3
"""Stage only level-zero public CT chunks needed by a TIFXYZ render."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
import json
import re
import shutil
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

import numpy as np
import tifffile


def get(url, limit, allow_missing=False):
    for attempt in range(3):
        try:
            with urlopen(url, timeout=35) as response:
                data = response.read(limit + 1)
            if len(data) > limit:
                raise ValueError(f'Object exceeds the byte bound: {url}')
            return data
        except HTTPError as exc:
            if exc.code == 404 and allow_missing:
                return None
            if exc.code < 500 and exc.code != 429:
                raise
            if attempt == 2:
                raise
        except (URLError, TimeoutError):
            if attempt == 2:
                raise
        time.sleep(attempt + 1)


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.part')
    temp.write_bytes(data)
    temp.replace(path)


def keys(mesh, chunks, shape, padding):
    coords = np.stack([tifffile.imread(mesh / f'{axis}.tif') for axis in 'zyx'], axis=-1)
    valid = np.isfinite(coords).all(axis=-1) & (coords >= 0).all(axis=-1)
    quad = valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:]
    corners = np.stack([a[quad] for a in (coords[:-1, :-1], coords[1:, :-1], coords[:-1, 1:], coords[1:, 1:])])
    if not corners.size:
        raise ValueError(f'No finite mesh faces in {mesh}')
    low = np.maximum(0, np.floor((corners.min(axis=0) - padding) / chunks).astype(int))
    high = np.minimum((shape - 1) // chunks, np.floor((corners.max(axis=0) + padding) / chunks).astype(int))
    return set().union(*(product(*(range(a, b + 1) for a, b in zip(start, end, strict=True)))
                         for start, end in np.unique(np.stack((low, high), axis=1), axis=0)))


def stage(url, out, meshes, padding, budget):
    if not re.fullmatch(r'https://vesuvius-challenge-open-data\.s3\.us-east-1\.amazonaws\.com/[A-Za-z0-9]+/volumes/[A-Za-z0-9.\-]+\.zarr', url):
        raise ValueError('Expected a pinned public Vesuvius scan URL')
    for part in ('.zgroup', '.zattrs', 'meta.json', '0/.zarray', '0/.zattrs'):
        data = get(f'{url}/{part}', 256_000, allow_missing=part in ('0/.zattrs', 'meta.json'))
        if data is not None:
            if part == '.zattrs':
                save(out / 'source.zattrs.json', data)
                attributes = json.loads(data)
                for entry in attributes.get('multiscales', []):
                    entry['datasets'] = [level for level in entry['datasets'] if level['path'] == '0']
                data = json.dumps(attributes).encode()
            save(out / part, data)
    meta = json.loads((out / '0/.zarray').read_text())
    if meta['dtype'] != '|u1' or meta.get('dimension_separator', '.') != '/':
        raise ValueError(f'Unexpected CT chunk metadata: {meta}')
    chunk_shape, shape = np.asarray(meta['chunks']), np.asarray(meta['shape'])
    picked = set()
    for mesh in meshes:
        picked.update(keys(mesh, chunk_shape, shape, padding))
    maximum = int(np.prod(chunk_shape)) + 64_000
    pending = [key for key in sorted(picked) if not (out / '0' / '/'.join(map(str, key))).exists()]
    print(f'{len(picked):,} needed chunks, {len(pending):,} pending, '
          f'{len(pending)*maximum/2**30:.2f} GiB upper bound', flush=True)
    if len(pending) * maximum > budget or len(pending) * maximum + 2**30 > shutil.disk_usage(out).free:
        raise RuntimeError('Requested chunks exceed the download or storage budget')

    lock = threading.Lock()
    written = 0

    def fetch(key):
        nonlocal written
        suffix = '/'.join(map(str, key))
        data = get(f'{url}/0/{suffix}', maximum, allow_missing=True)
        if data is None:
            return False
        save(out / '0' / suffix, data)
        with lock:
            written += len(data)
        return True

    present = len(picked) - len(pending)
    with ThreadPoolExecutor(16) as pool:
        for index, found in enumerate(pool.map(fetch, pending), 1):
            present += found
            if index % 100 == 0:
                print(f'{index}/{len(pending)} checked; {written/2**30:.2f} GiB transferred', flush=True)
    manifest = {'source': url, 'chunk_shape': chunk_shape.tolist(), 'spatial_padding_voxels': padding,
                'possible_chunks': len(picked), 'present': present, 'downloaded_bytes': written,
                'meshes': [str(m) for m in meshes]}
    save(out / 'stage_receipt.json', (json.dumps(manifest, indent=2) + '\n').encode())
    print(json.dumps(manifest), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('url')
    parser.add_argument('out', type=Path)
    parser.add_argument('meshes', nargs='+', type=Path)
    parser.add_argument('--padding', type=int, default=23)
    parser.add_argument('--budget-gib', type=float, required=True)
    args = parser.parse_args()
    stage(args.url.rstrip('/'), args.out, args.meshes, args.padding, int(args.budget_gib * 2**30))
