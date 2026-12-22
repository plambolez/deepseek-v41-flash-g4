"""Rotate the three public prompts through the held-out position on a C4N."""

import argparse
import subprocess
import tempfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("activations", "layers", "capture"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    data = args.capture.read_bytes()
    stride = 40 * 20508
    if len(data) != 42 * stride:
        raise ValueError("use the three full public-fixture route traces")
    prompts = data[: 2 * stride], data[2 * stride : 37 * stride], data[37 * stride :]
    with tempfile.TemporaryDirectory() as work:
        path = Path(work) / "temporary.bin"
        for i, heldout in enumerate(prompts):
            train = b"".join(p for j, p in enumerate(prompts) if i != j)
            path.write_bytes(train + heldout)
            command = [args.activations.resolve(), args.layers, path, str(len(train) // stride)]
            result = subprocess.run(command, stdout=subprocess.PIPE, text=True, check=True)
            rows = result.stdout.splitlines()
            if len(rows) != len(heldout) // stride * 40 * 12:
                raise ValueError("incomplete projection evaluation")
            for row in rows:
                print(f"{i},{row}")


if __name__ == "__main__":
    main()
