"""Piecrust rank-2 edit for the pinned 1214 scratch pack only."""
import hashlib
import io
import json
from pathlib import Path
import sys

URL = ("https://huggingface.co/Piecrust/DeepSeek-V4.1-Flash-1214-Abliterated/"
       "resolve/c0e40dc1261420661da49d8df8aac7057584ffb1/abliteration-edit.npz")
SHA256 = "e87d7e146be0a6ef1d380fdc4f2e86f3f0599d5d4113c7ae8de460234b549346"


def verified(data):
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("unexpected Piecrust 1214 recipe digest")
    return data


def prepare(path):
    # GCE metadata values are text. Fetch only data, before requesting a VM.
    import base64
    import urllib.request
    with urllib.request.urlopen(URL, timeout=30) as response:
        path.write_bytes(base64.b64encode(verified(response.read(41781))))


def project(blocks, q, strength, rng):
    """Edit a stripe of whole columns. Type 46 stores four scales then 128 codes."""
    import numpy as np
    rows = len(q)
    scales = blocks[:, :, :4].reshape(rows // 32, 32, -1, 4)
    codes = blocks[:, :, 4:]
    if (np.any(scales == 255) or np.any(scales != scales[:, :1]) or
            np.any((codes & 127) == 127)):
        raise ValueError("invalid native MXFP8 block")
    # Positive E4M3 values, including subnormals. Negative codes set bit 7.
    i = np.arange(127)
    pos = np.ldexp(np.where(i < 8, i, 8 + i % 8).astype('f'), np.maximum(1, i // 8) - 10)
    lut = np.r_[pos, np.nan, -pos].astype('f')
    w = lut[codes].reshape(rows, -1, 4, 32)
    np.ldexp(w, blocks[:, :, :4, None].astype('i') - 127, out=w)
    matrix = w.reshape(rows, -1)
    matrix -= (strength * q) @ (q.T @ matrix)

    # Preserve the original 32x32 scale unless the edit would overflow E4M3.
    peak = np.abs(w).reshape(rows // 32, 32, -1, 4, 32).max(axis=(1, 4))
    exponent = np.maximum(scales[:, 0].astype('i') - 127,
                          np.ceil(np.log2(np.maximum(peak / 448, np.float32(2**-127)))))
    if not np.all(exponent <= 127):
        raise ValueError("nonfinite or unrepresentable edited weights")
    scales[:] = (exponent[:, None] + 127).astype('B')
    np.ldexp(w, 127 - blocks[:, :, :4, None].astype('i'), out=w)
    # Stochastic rounding between adjacent codes preserves small corrections in expectation.
    x = np.abs(w)
    exp = np.frexp(np.maximum(x, np.float32(2**-6)))[1] - 1
    units = np.ldexp(x, 3 - exp)
    lower = units.astype('i')
    rounded = lower + (rng.random(x.shape, dtype='f') < units - lower)
    encoded = rounded + 8 * (exp + 6)
    codes[:] = (encoded | (np.signbit(w).astype('B') << 7)).reshape(codes.shape)


def edits(tensors, size, strengths):
    jobs = []
    for layer, pair in enumerate(strengths):
        for strength, (name, width) in zip(pair, [('attn_output_b', 8192), ('ffn_down_shexp', 2304)]):
            if not strength:
                continue
            key = f"blk.{layer}.{name}.weight"
            t = tensors[key]
            start, length = t['offset'], t['bytes']
            if (t['type_id'] != 46 or t['shape'] != [width, 5120] or
                    length != 5120 * (width // 128) * 132 or not 0 <= start <= size - length):
                raise ValueError(f"unexpected tensor layout for {key}")
            jobs.append((start, start + length, strength))
    jobs.sort()
    if len(jobs) != 62 or any(a[1] > b[0] for a, b in zip(jobs, jobs[1:])):
        raise ValueError("invalid 1214 edit ranges")
    return jobs


def apply(pack, meta, dense):
    from concurrent.futures import ThreadPoolExecutor
    import numpy as np
    with np.load(io.BytesIO(verified(Path(__file__).with_suffix('.npz').read_bytes())),
                 allow_pickle=False) as edit:
        q, strengths = edit['Q'], edit['scales']
    with pack.open('rb') as f:
        f.seek(meta[0])
        data = f.read(meta[1])
    if hashlib.sha256(data).hexdigest() != meta[2]:
        raise ValueError("invalid native tensor directory")
    jobs = edits(json.loads(data)['tensors'], dense[1], strengths)

    def update(job):
        start, stop, strength = job
        rng = np.random.default_rng(start)
        blocks = np.memmap(pack, dtype='B', mode='r+', offset=dense[0] + start,
                           shape=(5120, (stop - start) // (5120 * 132), 132))
        for col in range(0, blocks.shape[1], 2):
            project(blocks[:, col:col+2], q, strength, rng)

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(update, jobs))


if __name__ == '__main__':
    apply(Path(sys.argv[1]), *json.loads(sys.argv[2]))
