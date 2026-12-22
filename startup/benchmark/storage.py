"""Iowa cold-start storage policy and per-launch operation estimates."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import http.client
import json
import subprocess
from urllib.parse import quote, urlencode

NATIVE = "native-1214/DeepSeek-V4.1-Flash-1214-"
# Regional, flat namespace, Standard. Integer nanodollars per operation.
CLASS_A = 5000
CLASS_B = 400


def inventory(bucket, token, prefixes):
    """Read metadata only. Include noncurrent versions since the guest pins generations."""
    base = "/storage/v1/b/" + quote(bucket, safe="")
    with closing(http.client.HTTPSConnection("storage.googleapis.com", timeout=15)) as conn:
        def get(path, **params):
            conn.request("GET", base + path + "?" + urlencode(params),
                         headers={"Authorization": "Bearer " + token})
            with conn.getresponse() as response:
                if response.status != 200:
                    raise RuntimeError(f"cannot check gs://{bucket} (HTTP {response.status})")
                return json.load(response)

        info = get("", fields="location,storageClass,hierarchicalNamespace,autoclass")
        if (info.get("location") != "US-CENTRAL1" or info.get("storageClass") != "STANDARD"
                or info.get("hierarchicalNamespace", {}).get("enabled") or info.get("autoclass", {}).get("enabled")):
            raise ValueError(f"gs://{bucket} must be flat regional Standard storage in us-central1")
        objects = {}
        pages = 0
        for prefix in prefixes:
            params = dict(prefix=prefix, versions="true", fields="nextPageToken,items(name,generation,storageClass)")
            while True:
                page = get("/o", **params)
                pages += 1
                for obj in page.get("items", []):
                    objects.setdefault(obj["name"], {})[obj["generation"]] = obj["storageClass"]
                if not page.get("nextPageToken"):
                    break
                params["pageToken"] = page["nextPageToken"]
        return objects, pages


def require_standard(objects, name, generation=None):
    versions = objects.get(name, {})
    # Without fetching the manifest on the controller, require all versions
    # of each named shard to be safe. Ignore unrelated archives and backups.
    classes = [versions.get(generation)] if generation else versions.values()
    if not classes or any(c != "STANDARD" for c in classes):
        raise ValueError(f"missing or non-Standard model object: {name}")


def preflight(index, *, bucket, generations, cache=False):
    """Run on the controller. The guest's object viewer cannot describe a bucket."""
    token = subprocess.check_output(["gcloud", "auth", "print-access-token"], text=True, timeout=30).strip()
    if not token:
        raise RuntimeError("no active gcloud credential for storage checks")
    buckets = {bucket: [NATIVE]}
    if cache:
        buckets[bucket].append("engram-1214/")
    if index:
        uri, index_generation = index.rsplit("#", 1)
        archive, name = uri.removeprefix("gs://").split("/", 1)
        folder = name.removesuffix("index.json")
        buckets.setdefault(archive, []).append(folder)
    with ThreadPoolExecutor(len(buckets)) as pool:
        results = {b: pool.submit(inventory, b, token, p) for b, p in buckets.items()}
        native, pages = results[bucket].result()
        for i, generation in enumerate(generations, 1):
            part = NATIVE + f"{i:02}.basalt"
            require_standard(native, part)
            require_standard(native, part, generation)
        if cache:
            for path in native:
                if path.startswith("engram-1214/") and path.endswith("/rows.bin"):
                    require_standard(native, path)
        if index:
            objects, n = results[archive].result()
            if archive != bucket:
                pages += n
            require_standard(objects, name, index_generation)
            for tier in ("cpu", "gpu"):
                for layer in range(40):
                    require_standard(objects, f"{folder}{tier}/{layer:02}")
    return dict(bucket_gets=len(buckets), lists=pages)


def estimate(events, preflight):
    """Use one cumulative snapshot, never sum repeated SSH or progress records."""
    names = {row["event"] for row in events}
    snapshot = next((row["gcs"] for row in reversed(events) if "gcs" in row), None)
    if snapshot:
        attempts = snapshot["attempts"].copy()
        retries = snapshot["retries"]
        limit = snapshot["limit"]
        optional = snapshot["optional"]
        status = "metered" if {"engram_ready", "local_pack_ready"} & names else "partial"
    else:
        # Earlier immutable images reported completed ranges and logical
        # misses only. Never claim these include retries or in-flight work.
        demand = next((r for r in reversed(events) if "remote" in r and r["event"] in
                       ("engram_direct", "engram_pages", "engram_rows")), {})
        attempts = dict(bulk=sum(r["requests"] for r in events if r["event"] == "stage_ranges"),
                        experts=15360 if any(r["event"] == "expert_stream_ready" and not r.get("oracle")
                                            for r in events) else 0,
                        foreground=demand.get("remote", 0), prediction=demand.get("predicted", 0),
                        hedge=demand.get("hedges", 0), metadata=4 * ("stage_start" in names)
                        + 2 * ("expert_plan" in names and "fmx_start" in names))
        retries = None
        limit = optional = None
        status = "legacy_partial" if events else "unavailable"
    attempts["bucket"] = preflight["bucket_gets"]
    gets = sum(attempts.values())
    lists = preflight["lists"]
    total = gets * CLASS_B + lists * CLASS_A
    replay = attempts.get("replay", 0) * CLASS_B
    return dict(status=status, gets=gets, lists=lists, attempts=attempts, retries=retries,
                optional_gets=optional, optional_limit=limit, estimated_usd=total / 1e9,
                startup_usd=(total - replay) / 1e9, replay_usd=replay / 1e9)


def report(trace, validation, *, announce=True):
    rows = []
    for name in ("guest.jsonl", "watch.log"):
        path = trace.path / name
        if path.exists():
            rows = [json.loads(line) for line in path.read_text(errors="replace").splitlines(keepends=True)
                    if line.startswith("{") and line.endswith("\n")]
            if rows:
                break
    record = estimate(rows, validation)
    trace.save("storage.json", record)
    if announce:
        trace.mark("storage_cost", **record)
    return record
