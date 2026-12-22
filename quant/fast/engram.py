"""Build the priority index for a disposable in-memory copy of frequent Engram rows."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from workload.cases import held_out, source

META_SHA = "87d64a0909d958ce6544a346e9528210ee5e6e5983f152883c3af9a099b0f470"
ROWS = 256 * 65536


def corpus(cache):
    # Reuse the public development split. No prompts, completions or access logs.
    with gzip.open(source(cache, "oasst.jsonl.gz")) as data:
        for line in data:
            row = json.loads(line)
            if (row["lang"] != "en" or row["deleted"] or row["synthetic"]
                    or not row.get("review_result") or held_out(row["message_tree_id"])):
                continue
            if not any(row["labels"].get(k, {}).get("value", 0) > 0 for k in
                       ("pii", "spam", "sexual_content", "hate_speech", "not_appropriate", "violence")):
                yield row["text"]
    for doc in json.loads(source(cache, "squad-train.json").read_bytes())["data"]:
        if not held_out(doc["title"]):
            for item in doc["paragraphs"]:
                yield item["context"]
    for line in source(cache, "edits.jsonl").read_text().splitlines():
        edit = json.loads(line)
        if not held_out(edit["instance_id"].rsplit("-", 1)[0].replace("__", "/")):
            yield edit["model_patch"]


def histories(cache, vocab, pad):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(source(cache, "tokenizer.json")))
    # Shared application instructions and reference documentation are reusable
    # even on a first visit. Give these public documents priority over rare text.
    docs = [source(cache, name).read_text() for name in ("codex.md", "interface.md")]
    docs.extend(corpus(cache))
    blocks = []
    for i in range(0, len(docs), 512):
        blocks.extend(np.r_[np.full(3, pad, dtype="uint64"), vocab[item.ids]]
                      for item in tokenizer.encode_batch(docs[i:i+512], add_special_tokens=False) if item.ids)
    starts = np.cumsum([0] + list(map(len, blocks)))
    print(len(blocks), "documents,", int(starts[-1])-3*len(blocks), "tokens", flush=True)
    return np.concatenate(blocks), starts


def select(tokens, starts, geometry, limit=ROWS):
    mult = np.asarray(geometry["ple.layer_multipliers"], dtype="uint64").reshape(2, 4)
    primes = np.asarray(geometry["ple.head_vocab_sizes"], dtype="uint64").reshape(2, 3, 8)
    base = np.asarray(geometry["ple.head_offsets"], dtype="uint64").reshape(2, 3, 8)
    # Count normalized n-grams using the first layer's rolling hash. A collision
    # here can affect priority only. Row IDs use the complete, independent hashes.
    keys = np.zeros((len(tokens), 3), dtype="uint64")
    h = tokens * mult[0, 0]
    for j in range(1, 4):
        h[j:] ^= tokens[:-j] * mult[0, j]
        keys[:, j-1] = (h & np.uint64((1 << 62)-1)) | np.uint64(j << 62)
    for i in range(3):
        keys[starts[:-1]+i] = 0
    _, first, counts = np.unique(keys, return_index=True, return_counts=True)
    counts[first < 3*starts[2]] += counts.max()
    order = np.argsort(-counts[1:], kind="stable")[:limit // 12] + 1
    pos, length = np.divmod(first[order], 3)
    del keys, first, counts, order
    rows = np.empty((len(pos), 2, 8), dtype="<u4")
    for layer in (0, 1):
        h = tokens[pos] * mult[layer, 0]
        for j in range(1, 4):
            h ^= np.where(length >= j-1, tokens[pos-j] * mult[layer, j], np.uint64(0))
        rows[:, layer] = h[:, None] % primes[layer, length] + base[layer, length]
    # Keep each row once, in priority order, then store a sorted row -> rank index.
    ids, first = np.unique(rows, return_index=True)
    chosen = np.sort(np.argsort(first)[:limit])
    if len(chosen) != limit:
        raise ValueError("too few distinct rows")
    return ids[chosen], np.argsort(np.argsort(first[chosen])).astype("<u4")


def build(meta, cache, output):
    raw = meta.read_bytes()
    if hashlib.sha256(raw).hexdigest() != META_SHA:
        raise ValueError("expected the native 1214 meta section")
    info = json.loads(raw)
    vocab = np.asarray(info["gguf_kv"]["deepseek41.engram.token_map"], dtype="uint64")
    geometry = info["engram"]
    cache.mkdir(parents=True, exist_ok=True)
    ids, ranks = select(*histories(cache, vocab, vocab[geometry["engram.pad_token_id"]]), geometry)
    with output.open("xb") as f:
        ids.tofile(f)
        ranks.tofile(f)
    print(hashlib.sha256(output.read_bytes()).hexdigest(), output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("meta", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--cache", type=Path, default=Path.home()/".cache/ds41-workload")
    args = cli.parse_args()
    build(args.meta, args.cache, args.output)
