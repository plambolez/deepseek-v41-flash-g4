"""Relay a public native part into a create-only GCS upload with bounded RAM."""
from concurrent.futures import ThreadPoolExecutor
from collections import deque
import argparse
import hashlib
import os
import re
import sys
import time

import requests

PARTS = {
    "01": (288792511757, "8e4eff92411240ae426dbc2a4712b610317f6a013017bd6c6290af20fef9ad5c"),
    "02": (221954725700, "4ec246e59ccaec4e13e7825b71a477fcd34aeac5be2af86850e11d5b912b82e9"),
}
REPO = "https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1214-Basalt/resolve/1e350a449593b6c9b260ddd514fce81d7bfa714a/"
STEP = 128 << 20


def fetch(url, start, end, size, auth=None):
    for attempt in range(8):
        try:
            r = requests.get(url, headers={"Range": f"bytes={start}-{end-1}", "Accept-Encoding": "identity",
                                           **({"Authorization": "Bearer " + auth} if auth else {})},
                             timeout=(15, 90), stream=True)
            with r:
                if (r.status_code == 206 and r.headers.get("Content-Range") == f"bytes {start}-{end-1}/{size}"
                        and len(r.content) == end-start):
                    return r.content
                if r.status_code == 429:
                    time.sleep(int(r.headers.get("Retry-After", "30")))
        except requests.RequestException:
            pass
        time.sleep(min(2 ** attempt, 30))
    raise RuntimeError(f"source range failed at {start}")


def put(session, uri, data, start, size):
    end = start + len(data)
    cursor = start
    query = False
    for attempt in range(10):
        body = b"" if query else data[cursor-start:]
        content_range = f"bytes */{size}" if query else f"bytes {cursor}-{end-1}/{size}"
        try:
            r = session.put(uri, headers={"Content-Range": content_range},
                            data=body, timeout=(15, 120), allow_redirects=False)
        except requests.RequestException:
            r = None
        if r is not None and r.status_code in (200, 201):
            if end != size or int(r.json()["size"]) != size:
                raise RuntimeError("unexpected committed object size")
            return
        if r is not None and r.status_code == 308:
            cursor = int(r.headers["Range"].split("-")[-1]) + 1 if "Range" in r.headers else 0
            if cursor == end and end < size:
                return
            if not start <= cursor < end:
                raise RuntimeError("invalid upload offset")
            query = False
            continue
        if r is not None and r.status_code < 500 and r.status_code not in (408, 429):
            raise RuntimeError(f"upload failed with HTTP {r.status_code}")
        query = True
        time.sleep(min(2 ** attempt, 30))
    raise RuntimeError(f"upload retries exhausted at {start}")


def file_chunk(path, offset, end):
    with open(path, "rb") as source:
        source.seek(offset)
        data = source.read(end-offset)
    if len(data) != end-offset:
        raise IOError("short local file")
    return data


def relay(number, auth=None, path=None):
    bucket = os.environ.get("BUCKET", "")
    if not re.fullmatch(r"[a-z0-9][a-z0-9._-]+[a-z0-9]", bucket):
        raise ValueError("set BUCKET to a bucket name without gs://")
    upload = f"https://storage.googleapis.com/upload/storage/v1/b/{bucket}/o"
    size, expected = PARTS[number]
    name = f"DeepSeek-V4.1-Flash-1214-{number}.basalt"
    if path and os.path.getsize(path) != size:
        raise ValueError("unexpected source size")
    token = requests.get("http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token",
                         headers={"Metadata-Flavor": "Google"}, timeout=10).json()["access_token"]
    session = requests.Session()
    res = session.post(upload, params={"uploadType": "resumable", "ifGenerationMatch": "0"},
                       headers={"Authorization": "Bearer " + token, "X-Upload-Content-Length": str(size)},
                       json={"name": "native-1214/" + name, "metadata": {"sha256": expected}}, timeout=30)
    res.raise_for_status()
    uri = res.headers["Location"]
    digest = hashlib.sha256()
    begin = time.monotonic()
    print("Local file" if path else f"Eight parallel workers, authenticated: {bool(auth)}", flush=True)
    with ThreadPoolExecutor(1 if path else 8) as pool:
        pending = deque()
        offsets = iter(range(0, size, STEP))
        for start in range(0, size, STEP):
            while len(pending) < (3 if path else 12):
                offset = next(offsets, None)
                if offset is None:
                    break
                end = min(size, offset + STEP)
                if path:
                    pending.append(pool.submit(file_chunk, path, offset, end))
                else:
                    pending.append(pool.submit(fetch, REPO + name, offset, end, size, auth))
            data = pending.popleft().result()
            digest.update(data)
            if start + len(data) == size and digest.hexdigest() != expected:
                raise RuntimeError("SHA-256 mismatch before final upload")
            put(session, uri, data, start, size)
            if start % (4 << 30) == 0:
                print(name, start + len(data), round(time.monotonic()-begin, 1), flush=True)
    print("verified and committed", name, digest.hexdigest(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("part", choices=PARTS)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--file")
    source.add_argument("--auth-stdin", action="store_true")
    args = parser.parse_args()
    secret = sys.stdin.readline().strip() if args.auth_stdin else None
    if args.auth_stdin and not secret:
        parser.error("missing authentication input")
    relay(args.part, secret, args.file)
