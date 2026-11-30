#!/usr/bin/env python3
"""Materialise the task_vectors image datasets that cannot be auto-downloaded.

MNIST, SVHN and GTSRB come straight from torchvision. The other five have dead
or manual sources (Stanford Cars' mirror now 404s, EuroSAT's DFKI host is
unreachable), so they are pulled from the HuggingFace mirrors the model-merging
community pairs with these checkpoints and written out as ImageFolder trees.

Class directories are named "<index>_<classname>" so ImageFolder's alphabetical
ordering reproduces the dataset's own label order -- the classification heads
are built in that order, and a permutation would silently destroy accuracy.
The clean names are kept alongside in classnames.json.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List

DATASETS: Dict[str, Dict[str, str]] = {
    "Cars": {"repo": "tanganke/stanford_cars", "dirname": "stanford_cars"},
    "DTD": {"repo": "tanganke/dtd", "dirname": "dtd"},
    "EuroSAT": {"repo": "tanganke/eurosat", "dirname": "eurosat"},
    "RESISC45": {"repo": "tanganke/resisc45", "dirname": "resisc45"},
    "SUN397": {"repo": "tanganke/sun397", "dirname": "sun397"},
}


def sanitize(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_").lower() or "class"


def materialize(name: str, data_location: Path, *, overwrite: bool = False) -> None:
    import datasets as hfds
    from huggingface_hub import snapshot_download

    spec = DATASETS[name]
    out_root = data_location / spec["dirname"]
    marker = out_root / "classnames.json"
    if marker.exists() and not overwrite:
        print(f"[{name}] already prepared at {out_root}; use --overwrite to rebuild")
        return

    print(f"[{name}] downloading {spec['repo']} (train+test only)")
    repo_dir = Path(
        snapshot_download(
            spec["repo"],
            repo_type="dataset",
            allow_patterns=["data/train-*", "data/test-*"],
        )
    )

    data_files = {
        split: sorted(str(p) for p in (repo_dir / "data").glob(f"{split}-*.parquet"))
        for split in ("train", "test")
    }
    for split, files in data_files.items():
        if not files:
            raise SystemExit(f"[{name}] no parquet files found for split '{split}'")

    dataset = hfds.load_dataset("parquet", data_files=data_files)
    classnames: List[str] = dataset["train"].features["label"].names
    print(f"[{name}] {len(classnames)} classes, "
          + ", ".join(f"{s}={len(dataset[s])}" for s in ("train", "test")))

    dir_names = [f"{index:03d}_{sanitize(cn)}" for index, cn in enumerate(classnames)]

    for split in ("train", "test"):
        split_root = out_root / split
        for dir_name in dir_names:
            (split_root / dir_name).mkdir(parents=True, exist_ok=True)

        written = 0
        for index, record in enumerate(dataset[split]):
            image = record["image"]
            if image.mode not in ("RGB", "L"):
                image = image.convert("RGB")
            target = split_root / dir_names[record["label"]] / f"{index:07d}.jpg"
            image.convert("RGB").save(target, "JPEG", quality=95)
            written += 1
            if written % 5000 == 0:
                print(f"[{name}] {split}: {written}/{len(dataset[split])}", flush=True)
        print(f"[{name}] {split}: wrote {written} images")

    marker.write_text(json.dumps(classnames, indent=2), encoding="utf-8")
    print(f"[{name}] done -> {out_root}")


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare CLIP image datasets")
    parser.add_argument(
        "--data-location",
        default="/mnt/data/users/utkarsh.agarwal/clip_data",
        help="Root passed to the task_vectors dataset registry",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=sorted(DATASETS),
        choices=sorted(DATASETS),
        help="Which datasets to prepare",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    location = Path(args.data_location).expanduser()
    location.mkdir(parents=True, exist_ok=True)
    for name in args.datasets:
        materialize(name, location, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
