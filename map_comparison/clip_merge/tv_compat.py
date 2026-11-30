"""Interop with the vendored task_vectors checkpoints.

The published checkpoints are ``torch.save(module)`` pickles of a whole
``src.modeling.ImageEncoder``, so ``src`` must be importable under that exact
name before anything can be unpickled.
"""
from __future__ import annotations

import os
import pickle
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional

_DEFAULT_ROOT = Path(__file__).resolve().parent.parent / "external" / "task_vectors"


def task_vectors_root() -> Path:
    root = Path(os.environ.get("TASK_VECTORS_ROOT", _DEFAULT_ROOT)).expanduser().resolve()
    if not (root / "src").is_dir():
        raise FileNotFoundError(
            f"task_vectors checkout not found at {root}; clone it there or set TASK_VECTORS_ROOT"
        )
    return root


_ROOT = task_vectors_root()
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import torch  # noqa: E402

_LOAD_LOCK = threading.Lock()


def load_encoder(path: str | Path, *, map_location: str = "cpu") -> Any:
    """Unpickle a task_vectors checkpoint.

    Two quirks are handled here:
      - torch >= 2.6 defaults to ``weights_only=True``, which refuses these files;
      - one released file (ViT-B-16/Cars/finetuned.pt) is a bare protocol-4
        pickle rather than a torch zip archive, so torch raises "Invalid magic
        number" on it. It is not corrupt; plain ``pickle.load`` reads it.
    """
    path = str(path)
    with _LOAD_LOCK:
        try:
            return torch.load(path, weights_only=False, map_location=map_location)
        except RuntimeError as exc:
            if "magic number" not in str(exc).lower():
                raise
            with open(path, "rb") as fh:
                return pickle.load(fh)


def patch_task_vectors_loader() -> None:
    """Route task_vectors' own ``utils.torch_load`` through :func:`load_encoder`.

    ``ClassificationHead.load`` and ``ImageEncoder.load`` call bare
    ``torch.load(path)``, which fails on torch >= 2.6.
    """
    import src.utils as tv_utils

    if getattr(tv_utils.torch_load, "_clip_patched", False):
        return

    def torch_load(save_path, device=None):
        model = load_encoder(save_path)
        if device is not None:
            model = model.to(device)
        return model

    torch_load._clip_patched = True
    tv_utils.torch_load = torch_load

    import src.modeling as tv_modeling

    tv_modeling.utils.torch_load = torch_load


@dataclass
class TVArgs:
    """Stand-in for the argparse Namespace task_vectors' helpers expect."""

    model: str
    save: str
    data_location: str
    device: str = "cuda"
    batch_size: int = 128
    num_workers: int = 8
    openclip_cachedir: Optional[str] = None
    cache_dir: Optional[str] = None
    eval_datasets: Optional[List[str]] = None
    results_db: Optional[str] = None
    train_dataset: Optional[str] = None
    load: Optional[str] = None
