"""Pinned range sources. The native call writes into a caller-owned writable buffer."""
import ctypes as ct
from dataclasses import dataclass, field
from functools import lru_cache
import os
from pathlib import Path
import re
import sys
import threading
import time
from urllib.parse import quote, urlsplit

import requests

MIB = 1 << 20
HERE = Path(__file__).resolve().parent
GCS = "https://storage.googleapis.com/storage/v1/b/"


def metadata_token():
    with requests.get(
            "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token",
            headers={"Metadata-Flavor": "Google"}, timeout=5, allow_redirects=False) as response:
        response.raise_for_status()
        return response.json()["access_token"]


class Credentials:
    """Serialize refreshes across workers without passing secrets on the command line."""
    def __init__(self, refresh=metadata_token, initial=None):
        self.refresh, self.value = refresh, initial
        self.lock = threading.Lock()

    def get(self, rejected=None):
        with self.lock:
            if self.value is None or self.value == rejected:
                self.value = self.refresh()
            if not self.value or any(c in self.value for c in "\r\n\0"):
                raise ValueError("invalid credential")
            return self.value


@dataclass(frozen=True)
class Source:
    url: str = field(repr=False)
    size: int
    generation: int = 0
    etag: str = ""
    bucket: str = ""
    name: str = ""
    credentials: Credentials = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        if not 0 < self.size < (1 << 63):
            raise ValueError("invalid remote size")
        if any(c in s for s in (self.url, self.etag, self.bucket, self.name) for c in "\r\n\0"):
            raise ValueError("invalid source fields")
        u = urlsplit(self.url)
        if u.username is not None or not u.hostname or (u.scheme != "https" and
                (u.scheme != "http" or u.hostname not in ("localhost", "127.0.0.1", "::1"))):
            raise ValueError("use HTTPS or a loopback test server")
        if self.generation:
            if (not self.bucket or not self.name or not 0 < self.generation < (1 << 63)
                    or self.url != _media_url(self.bucket, self.name, self.generation)):
                raise ValueError("invalid pinned GCS URL")
        elif self.credentials is not None or not re.fullmatch(r'"[^"]+"', self.etag):
            raise ValueError("HTTP ranges require a strong ETag")

    @classmethod
    def gcs(cls, bucket, name, generation, size, credentials):
        return cls(_media_url(bucket, name, generation), int(size), int(generation), "", bucket, name, credentials)

    @classmethod
    def open(cls, uri, *, generation=None, credentials=None, standard=False):
        """Resolve GCS metadata once or pin the final HTTPS endpoint to its ETag."""
        u = urlsplit(uri)
        if u.scheme == "gs":
            bucket, name = u.netloc, u.path[1:]
            if not bucket or not name or u.query or u.fragment:
                raise ValueError("expected gs://bucket/object")
            credentials = credentials or Credentials()
            url = _object_url(bucket, name)
            with requests.get(url, params={"generation": int(generation)} if generation else {},
                              headers={"Authorization": "Bearer " + credentials.get()},
                              timeout=30, allow_redirects=False) as response:
                if response.status_code != 200:
                    raise IOError(f"GCS metadata failed (HTTP {response.status_code})")
                meta = response.json()
            if standard and meta.get("storageClass") != "STANDARD":
                raise ValueError("model object must use Standard storage")
            if generation is not None and int(meta["generation"]) != int(generation):
                raise ValueError("unexpected generation")
            return cls.gcs(bucket, name, meta["generation"], meta["size"], credentials)
        if generation is not None or credentials is not None:
            raise ValueError("generation and credentials apply only to GCS")
        # Validate before sending a request. No redirects to a different source.
        cls(uri, 1, etag='"probe"')
        try:
            response = requests.get(uri, headers={"Range": "bytes=0-0", "Accept-Encoding": "identity"},
                                    timeout=30, stream=True, allow_redirects=False)
        except requests.RequestException:
            raise IOError("failed to open HTTP source") from None
        with response:
            span = re.fullmatch(r"bytes 0-0/(\d+)", response.headers.get("Content-Range", ""))
            if response.status_code != 206 or not span:
                raise IOError("server must support byte ranges at the supplied URL")
            return cls(uri, int(span[1]), etag=response.headers.get("ETag", ""))


def _object_url(bucket, name):
    return GCS + quote(bucket, safe="") + "/o/" + quote(name, safe="")


def _media_url(bucket, name, generation):
    return _object_url(bucket, name) + "?alt=media&generation=" + str(int(generation))


@lru_cache(maxsize=2)
def _load(backend):
    path = HERE / f"libds41_{backend}.so"
    if not path.is_file():
        return None
    get = ct.CDLL(str(path)).ds41_read_v1
    get.argtypes = [ct.c_char_p] * 5 + [ct.c_int64, ct.c_int64, ct.c_int,
                    ct.c_int64, ct.c_void_p, ct.c_int64, ct.POINTER(ct.c_double)]
    get.restype = ct.c_int
    return get


def choose_backend(source, backend):
    if backend == "auto":
        return "curl" if _load("curl") else "python"
    if backend == "grpc" and not source.generation:
        raise ValueError("gRPC requires a GCS source")
    if backend not in ("curl", "grpc", "python"):
        raise ValueError("unknown backend")
    if backend != "python" and _load(backend) is None:
        raise RuntimeError(f"missing {backend} backend, run cloud/ds41_download/build {backend}")
    return backend


@lru_cache(maxsize=1)
def _use_directory():
    return (sys.platform == "linux" and any(Path("/etc/ssl/certs").glob("????????.0"))
            and not any(os.environ.get(k) for k in ("SSL_CERT_FILE", "CURL_CA_BUNDLE", "REQUESTS_CA_BUNDLE")))


class Client:
    """Share one client across workers. Each worker reuses its own HTTP connection."""
    before_attempt = None  # Capability check for injected launchers on old images.

    def __init__(self, source, backend="auto", *, attempts=4, before_attempt=None):
        self.source = source
        self.backend = choose_backend(source, backend)
        self.attempts = attempts
        self.before_attempt = before_attempt
        self._native = None if self.backend == "python" else _load(self.backend)
        self._local = threading.local()
        if attempts < 1:
            raise ValueError("expected at least one attempt")

    @property
    def size(self):
        return self.source.size

    @property
    def generation(self):
        return str(self.source.generation)

    def _python(self, offset, target, token, block):
        if not hasattr(self._local, "session"):
            self._local.session = requests.Session()
            if _use_directory():
                self._local.session.verify = "/etc/ssl/certs"
        end = offset + len(target) - 1
        headers = {"Range": f"bytes={offset}-{end}", "Accept-Encoding": "identity"}
        if token:
            headers["Authorization"] = "Bearer " + token
        if self.source.etag:
            headers["If-Match"] = self.source.etag
        begin = time.monotonic()
        try:
            with self._local.session.get(self.source.url, headers=headers, allow_redirects=False,
                                         timeout=(10, 90), stream=True) as response:
                wait = time.monotonic() - begin
                if response.status_code != 206:
                    return response.status_code, wait
                h = response.headers
                if (h.get("Content-Range") != f"bytes {offset}-{end}/{self.size}"
                        or h.get("Content-Encoding", "identity").lower() != "identity"
                        or int(h.get("Content-Length", len(target))) != len(target)
                        or (self.source.etag and h.get("ETag") != self.source.etag)):
                    raise IOError("unexpected HTTP range headers")
                cursor = 0
                pieces = ((response.content,) if block == 0 else
                          response.iter_content(chunk_size=min(block or 8 * MIB, len(target))))
                for part in pieces:
                    if len(part) > len(target) - cursor:
                        raise IOError("oversized HTTP response")
                    target[cursor:cursor + len(part)] = part
                    cursor += len(part)
                return (0 if cursor == len(target) else -1), wait
        except requests.RequestException:
            return -1, 0

    def _get(self, start, target, token, block):
        if self._native is None:
            return self._python(start, target, token, block)
        s, wait = self.source, ct.c_double()
        addr = ct.addressof(ct.c_char.from_buffer(target))
        code = self._native(s.url.encode(), token.encode(), s.etag.encode(), s.bucket.encode(), s.name.encode(),
                            s.generation, s.size, int(_use_directory()), start, addr, len(target), ct.byref(wait))
        return code, wait.value

    def readinto(self, start, destination, *, timing=None, block=None):
        with memoryview(destination).cast("B") as target:
            n = len(target)
            if target.readonly or start < 0 or n <= 0 or start + n > self.size:
                raise ValueError("invalid destination or byte range")
            begin = time.monotonic()
            auth = self.source.credentials if self.backend != "grpc" else None
            for attempt in range(self.attempts):
                token = auth.get() if auth else ""
                if self.before_attempt is not None:
                    self.before_attempt(attempt)
                sent = time.monotonic()
                code, wait = self._get(start, target, token, block)
                if code == 0:
                    if timing:
                        timing(sent - begin + wait, max(0, time.monotonic() - sent - wait), attempt)
                    return n
                if code == 401 and auth:
                    auth.get(rejected=token)
                elif code != -1 and code not in (408, 429) and not 500 <= code < 600:
                    break
                elif attempt + 1 < self.attempts:
                    time.sleep(0.25 * 2 ** attempt)
            raise IOError(f"{self.backend} range failed at {start}, length {n}, status {code}")

    def read(self, start, size, *, timing=None, block=None):
        if start < 0 or size <= 0 or start + size > self.size:
            raise ValueError("range outside object")
        result = bytearray(size)
        self.readinto(start, result, timing=timing, block=block)
        return result
