"""Translate a pinned FMX1 archive into source ranges and permanent memory offsets."""
from base64 import b64decode
from dataclasses import dataclass
import json
import re
from pathlib import Path
import struct
from urllib.parse import urlsplit

import stream
from ds41_download import Client, Credentials, Source

LAYERS, EXPERTS = 40, 384
INDEX = struct.Struct("<385Q")
MAGIC = 0x31584D46
ROW_LENGTH = 160
TABLE_BYTES = (4 + 6 + 3 * 4096) * 4
MAX_BLOB = 2 * 18_800_640
MAX_INDEX = 2 << 20


def key(kind, layer):
    return f"{kind}/{layer:02}"


def keys():
    return [key(kind, i) for kind in ("cpu", "gpu") for i in range(LAYERS)]


def bounds(offsets, size):
    if (type(size) is not int or len(offsets) != EXPERTS + 1
            or any(type(n) is not int for n in offsets)
            or offsets[0] != 4096 or offsets[-1] != size
            or any(end % 256 or not 0 <= end - start <= MAX_BLOB
                   for start, end in zip(offsets, offsets[1:]))):
        raise ValueError("invalid FMX1 shard offsets or size")


def prefix(uri):
    url = urlsplit(uri)
    if (url.scheme != "gs" or not url.netloc or not url.path.startswith("/")
            or url.query or url.fragment or not url.path.strip("/")
            or any(s in ("", ".", "..") for s in url.path.strip("/").split("/"))):
        raise ValueError("expected gs://bucket/archive-prefix")
    return url.netloc, url.path.strip("/")


# The order here is also the packer's placement-map ABI. Publish explicit
# triples so a consumer cannot confuse a GPU-coded CPU shard with a CPU dot.
FORMATS = (("compact", "ram", "cpu"), ("paired", "vram", "gpu"),
           ("dense", "ram", "cpu"), ("paired", "ram", "gpu"))
MAGICS = (0x31555043, MAGIC, 0x32555043, MAGIC)


@dataclass(frozen=True)
class Layout:
    sources: dict
    tables: bytes
    placement: bytes
    stride: int
    warm_bytes: int
    cold_bytes: int
    device_bytes: int
    host_padding: int
    gpu_padding: int

    @property
    def row_aligned(self):
        return struct.unpack_from("<I", self.tables, 4)[0] == ROW_LENGTH

    @property
    def cold_start(self):
        return (self.warm_bytes + 4095) & ~4095 if self.cold_bytes else self.warm_bytes

    @property
    def ram_bytes(self):
        return self.cold_start + self.cold_bytes + self.host_padding

    @property
    def gpu_bytes(self):
        return self.device_bytes + self.gpu_padding

    def summary(self):
        return dict(warm_bytes=self.warm_bytes, cold_bytes=self.cold_bytes, device_bytes=self.device_bytes,
                    ram_bytes=self.ram_bytes, gpu_bytes=self.gpu_bytes, stride=self.stride,
                    host_padding=self.host_padding, gpu_padding=self.gpu_padding, cold_start=self.cold_start,
                    counts=[self.placement.count(i) for i in range(len(FORMATS))])


def parse(meta, uri, credentials=None, *, swap=True):
    bucket, root = prefix(uri)
    if (meta["version"] != 2 or meta["format"] != "FMX1" or meta["prefix"] != uri
            or meta["pack"] != stream.PACK_ID or meta["generations"] != list(stream.GENERATIONS)
            or type(meta["merged_zeros"]) is not bool or set(meta["shards"]) != set(keys())
            or len(meta["placement"]) != LAYERS * EXPERTS):
        raise ValueError("wrong archive or native model identity")
    tables = b64decode(meta["tables"], validate=True)
    if len(tables) != TABLE_BYTES:
        raise ValueError("bad FMX1 tables size")
    magic, length, bits, width = struct.unpack_from("<IIII", tables)
    # 160 tags complete-row packets with 144-block down groups.
    uniform = 256 <= length <= 2048 and length % 128 == 0 and 1105920 % (4 * length) == 0
    if (magic != MAGIC or width != 2 or not 9 <= bits <= 12
            or not (uniform or (length == ROW_LENGTH and bits == 10))):
        raise ValueError("unsupported paired FMX1 tables")
    # The offline inverse is pinned in the manifest but never added to
    # the serving sources. A compact CPU packet already keeps its signs.
    if length == ROW_LENGTH and meta["merged_zeros"]:
        repair = meta.get("zero_signs")
        if (not isinstance(repair, dict) or type(repair.get("size")) is not int
                or not 8 + LAYERS * EXPERTS * 4 <= repair["size"] <= 8 + LAYERS * EXPERTS * (4 + 1_105_920 * 4)
                or type(repair.get("generation")) is not int or repair["generation"] <= 0
                or not isinstance(repair.get("sha256"), str) or not re.fullmatch("[0-9a-f]{64}", repair["sha256"])):
            raise ValueError("missing or invalid offline zero signs")
    elif "zero_signs" in meta:
        raise ValueError("unexpected offline zero signs")
    stride = meta.get("swap_stride", 0)
    if type(stride) is not int or not 0 <= stride <= MAX_BLOB or stride % 256:
        raise ValueError("invalid swap stride")
    if not swap:
        stride = 0
    sources = {}
    for name in keys():
        info = meta["shards"][name]
        bounds(info["offsets"], info["size"])
        if (type(info["generation"]) is not int or info["generation"] <= 0
                or not re.fullmatch("[0-9a-f]{64}", info["sha256"])):
            raise ValueError("missing pinned shard identity")
        sources[name] = Source.gcs(bucket, root + "/" + name, info["generation"], info["size"], credentials)
    placement = bytes(FORMATS.index(tuple(row)) for row in meta["placement"])
    size = [0] * len(FORMATS)
    pad = [0] * len(FORMATS)
    for layer in range(LAYERS):
        cpu, gpu = (meta["shards"][key(k, layer)]["offsets"] for k in ("cpu", "gpu"))
        for e in range(EXPERTS):
            kind = placement[layer * EXPERTS + e]
            host, device = cpu[e+1] - cpu[e], gpu[e+1] - gpu[e]
            if bool(host) == bool(device) or bool(device) != (kind == 1):
                raise ValueError("each expert needs exactly one matching home")
            size[kind] += host + device
            if kind in (1, 3):
                pad[kind] += max(0, stride - host - device)
    layout = Layout(sources, tables, placement, stride, size[0] + size[2], size[3], size[1], pad[3], pad[1])
    if not (0 < layout.ram_bytes < 173 << 30 and 0 < layout.gpu_bytes < 90 << 30):
        raise ValueError("archive outside G4 capacity")
    return layout


def prepare(spec, directory, native, *, swap=True, backend="curl", meter=None):
    """Materialize only planning metadata from a single immutable index."""
    uri, sep, generation = spec.rpartition("#")
    if not sep or not generation.isdecimal() or not uri.endswith("/index.json") or int(generation) <= 0:
        raise ValueError("use a pinned gs://bucket/prefix/index.json#generation")
    prefix(uri)
    credentials = Credentials(stream.token)
    if meter:
        meter.record("metadata")
    index = Source.open(uri, generation=int(generation), credentials=credentials, standard=True)
    if index.size > MAX_INDEX:
        raise ValueError("oversized FMX1 manifest")
    client = Client(index, backend, before_attempt=meter.counter("metadata") if meter else None)
    meta = json.loads(client.read(0, index.size))
    layout = parse(meta, uri[:-len("/index.json")], credentials, swap=swap)
    directory = Path(directory)
    directory.mkdir(mode=0o700)
    for kind in ("cpu", "gpu"):
        (directory / kind).mkdir()
    for name, info in meta["shards"].items():
        (directory / name).write_bytes(INDEX.pack(*info["offsets"]))
    (directory / "tables.bin").write_bytes(layout.tables)
    (directory / "placement").write_bytes(layout.placement)
    with (directory / "sources").open("x") as out:
        print(generation, layout.stride, layout.ram_bytes, layout.gpu_bytes, file=out)
        for obj in [*layout.sources.values(), native]:
            print(obj.size, obj.generation, obj.url, file=out)
    (directory / "complete").write_bytes(b"FMX1-stream\n")
    return layout
