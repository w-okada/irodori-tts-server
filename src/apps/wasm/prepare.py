"""Pack an installed Irodori model for the wasm32 CPU kernels. No PyTorch needed."""

import argparse
import json
import shutil
import struct
import tempfile
from pathlib import Path

import numpy as np


def pack(source, target):
    with source.open("rb") as f:
        (length,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(length))
    meta = header.pop("__metadata__")
    meta["irn_layout"] = "wasm-q8-v1"
    entries = {"__metadata__": meta}
    # Write data to a temporary file so header length need not be guessed.
    with tempfile.TemporaryFile(dir=target.parent.parent) as out:

        def write(name, dtype, arr):
            start = out.tell()
            arr.tofile(out)
            entries[name] = dict(
                dtype=dtype, shape=arr.shape, data_offsets=[start, out.tell()]
            )

        for key, item in sorted(header.items(), key=lambda kv: kv[1]["dtype"] != "F32"):
            if key.startswith(
                ("prefix_encoder.", "prefix_norm.")
            ):  # continuation is unused
                continue
            if item["dtype"] == "I8":
                write(
                    key,
                    "I8",
                    np.memmap(
                        source,
                        dtype="i1",
                        mode="r",
                        offset=8 + length + item["data_offsets"][0],
                        shape=tuple(item["shape"]),
                    ),
                )
                continue
            if item["dtype"] != "F32":
                raise ValueError(f"expected FP32 source weights for {key}")
            a = np.memmap(
                source,
                dtype="<f4",
                mode="r",
                offset=8 + length + item["data_offsets"][0],
                shape=tuple(item["shape"]),
            )
            bert = key.startswith(
                ("pretrained_text_backbone.", "pretrained_caption_backbone.")
            )
            linear = key.startswith("blocks.") and (
                ".attention." in key or ".mlp." in key
            )
            if a.ndim == 2 and (bert or linear) and not key.endswith("_norm.weight"):
                rows, cols = a.shape
                scale = np.abs(a).max(axis=1) / np.float32(127)
                scale[scale == 0] = 1
                q = np.rint(a / scale[:, None]).astype(np.int8)
                if not key.endswith("tok_embeddings.weight"):
                    # [out/16, in, 16], directly consumed by the convolution kernel.
                    q = (
                        q.reshape(rows // 16, 16, cols)
                        .transpose(0, 2, 1)
                        .copy()
                        .reshape(rows, cols)
                    )
                write(key, "I8", q)
                write("irn_scale." + key, "F32", scale)
            else:
                write(key, "F32", a)

        data = json.dumps(entries, separators=(",", ":")).encode()
        data += b" " * (-(len(data) + 8) % 64)
        out.seek(0)
        with target.open("wb") as dest:
            dest.write(struct.pack("<Q", len(data)))
            dest.write(data)
            shutil.copyfileobj(out, dest, 1024 * 1024)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "data", type=Path, help="irodori-server data directory (read only)"
    )
    names = {
        "pdd-2-step": "PDD 2 step",
        "pdd-4-step": "PDD 4 step",
        "meanflow-4-step": "MeanFlow 4 step",
    }
    parser.add_argument("--model", choices=[*names, "all"], default="pdd-2-step")
    args = parser.parse_args()
    out = Path(__file__).resolve().parent / "build-web"
    out.mkdir(exist_ok=True)
    models = {}
    with tempfile.TemporaryDirectory(dir=out.parent, prefix="build-pack-") as tmp:
        stage = Path(tmp)
        shutil.copyfile(args.data / "codec/weights.pth", stage / "weights.pth")
        for key, label in names.items():
            if args.model not in (key, "all"):
                continue
            model = args.data / "models" / key
            dest = stage / key
            dest.mkdir()
            pack(model / "model.safetensors", dest / "model.irn")
            for file in ("tokenizer.json", "tokenizer_config.json"):
                shutil.copyfile(model / "tokenizer" / file, dest / file)
            sizes = {p.name: p.stat().st_size for p in dest.iterdir()}
            sizes["weights.pth"] = (stage / "weights.pth").stat().st_size
            models[key] = dict(label=label, sizes=sizes)
            print(key, sizes, flush=True)
        for path in stage.glob("*/*"):
            (out / path.parent.name).mkdir(exist_ok=True)
            path.replace(out / path.parent.name / path.name)
        (stage / "weights.pth").replace(out / "weights.pth")
        (stage / "manifest.json").write_text(json.dumps(models, indent=2))
        (stage / "manifest.json").replace(out / "manifest.json")


if __name__ == "__main__":
    main()
