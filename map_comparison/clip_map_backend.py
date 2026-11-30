"""Local-only CLIP evaluator using task_vectors' datasets and classifier pipeline.

No model construction, head generation, or data download is performed. The
published task_vectors checkpoints are trusted whole-module PyTorch pickles.
"""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import importlib
import importlib.metadata
import inspect
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time
from types import SimpleNamespace


PREPARED_DIRS = {
    "Cars": "stanford_cars", "DTD": "dtd", "EuroSAT": "eurosat",
    "RESISC45": "resisc45", "SUN397": "sun397",
}
EXPECTED_CLASSES = {"MNIST": 10, "SVHN": 10, "GTSRB": 43, "Cars": 196,
                    "DTD": 47, "EuroSAT": 10, "RESISC45": 45, "SUN397": 397}


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def file_identity(path):
    path = Path(path).expanduser().resolve(strict=True)
    if not path.is_file():
        raise FileNotFoundError(f"Expected a local file: {path}")
    return {"path": str(path), "size_bytes": path.stat().st_size,
            "sha256": file_hash(path)}


def _utcnow():
    return datetime.now(timezone.utc).isoformat()


def _stable_repr(value):
    return re.sub(r" at 0x[0-9a-fA-F]+", "", repr(value))


def _seed_worker(worker_id):
    """Worker RNGs derive from the loader's fixed, explicit torch generator."""
    import numpy as np
    import torch
    worker_seed = torch.initial_seed() % (2 ** 32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


@contextmanager
def _disable_downloads():
    """Keep upstream dataset/split code, force its four downloading classes local.

    Constructors then perform their normal integrity/existence checks, raising
    when assets are missing. No download helper is ever invoked.
    """
    import torchvision.datasets
    from src.datasets.cars import PytorchStanfordCars
    from src.datasets.gtsrb import PyTorchGTSRB

    classes = (torchvision.datasets.MNIST, torchvision.datasets.SVHN,
               PytorchStanfordCars, PyTorchGTSRB)
    originals = []
    try:
        for cls in classes:
            original = cls.__init__
            signature = inspect.signature(original)

            def local_init(*args, _original=original, _signature=signature, **kwargs):
                bound = _signature.bind(*args, **kwargs)
                bound.arguments["download"] = False
                return _original(*bound.args, **bound.kwargs)

            originals.append((cls, original))
            cls.__init__ = local_init
        yield
    finally:
        for cls, original in originals:
            cls.__init__ = original


class EvaluationError(RuntimeError):
    """Failure retaining the amount of work actually completed in this attempt."""

    def __init__(self, message, *, correct, total, seconds, started_at):
        super().__init__(message)
        self.partial = {"correct": correct, "total": total, "seconds": seconds,
                        "started_at": started_at, "completed_at": _utcnow()}


class Backend:
    """One encoder, cached CPU expert states, fixed local heads, exact top-1.

    ``evaluate(None, task, split)`` evaluates zero-shot CLIP. ``weights`` is the
    full simplex coefficient vector, in ``tasks`` order. Dataset initialization
    and hashing never run an encoder or read an image through preprocessing.
    """

    def __init__(self, args, tasks):
        import numpy as np
        import torch

        self.torch, self.np = torch, np
        self.args, self.tasks = args, list(tasks)
        random.seed(args.seed)
        np.random.seed(args.seed % (2 ** 32))
        torch.manual_seed(args.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        self.data_root = Path(args.data_location).expanduser().resolve(strict=True)
        self.tv_root = Path(args.task_vectors_root).expanduser().resolve(strict=True)
        if not (self.tv_root / "src" / "modeling.py").is_file():
            raise FileNotFoundError(f"Not a task_vectors checkout: {self.tv_root}")
        if "src" in sys.modules:
            source = Path(sys.modules["src"].__file__).resolve()
            if self.tv_root not in source.parents:
                raise RuntimeError(f"A different 'src' package is already imported: {source}")
        sys.path.insert(0, str(self.tv_root))
        from src.datasets.common import maybe_dictionarize
        from src.modeling import ImageClassifier
        self.maybe_dictionarize = maybe_dictionarize
        self.ImageClassifier = ImageClassifier

        self.device = torch.device(args.device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable; select --device cpu or prepare CUDA.")
        checkpoint_root = Path(args.checkpoints_dir).expanduser().resolve(strict=True)
        head_root = Path(args.heads_dir or checkpoint_root).expanduser().resolve(strict=True)
        zeroshot_path = Path(args.pretrained_checkpoint or checkpoint_root / "zeroshot.pt")
        expert_paths = {}
        for task in self.tasks:
            # The released bundle uses Task/; MAP also supports TaskVal/ layouts.
            choices = [checkpoint_root / task / "finetuned.pt",
                       checkpoint_root / f"{task}Val" / "finetuned.pt"]
            expert_paths[task] = next((p for p in choices if p.is_file()), choices[0])
        head_paths = {task: head_root / f"head_{task}.pt" for task in self.tasks}
        all_paths = [zeroshot_path, *expert_paths.values(), *head_paths.values()]
        missing = [str(p) for p in all_paths if not p.is_file()]
        if missing:
            raise FileNotFoundError("Missing local CLIP assets; prepare these files first:\n" +
                                    "\n".join(missing))

        print("[preflight] Hashing local checkpoints and classification heads.", flush=True)
        self.provenance = {
            "model": "CLIP ViT-B/32 (OpenAI, task_vectors whole-module checkpoints)",
            "merge": "theta = sum_i w_i theta_i over all floating encoder state; fixed task heads",
            "task_order": self.tasks,
            "zero_shot_checkpoint": file_identity(zeroshot_path),
            "expert_checkpoints": {task: file_identity(path) for task, path in expert_paths.items()},
            "classification_heads": {task: file_identity(path) for task, path in head_paths.items()},
            "task_vectors": self._source_identity(),
            "packages": self._package_versions(),
            "dataset_root": str(self.data_root),
            "requested_layout": args.dataset_layout,
            "validation_split_seed": 0,
            "validation_split_note": "Upstream split seed 0 is independent of MAP search seed.",
            "evaluation_rng_policy": {
                "seed": args.seed, "python_numpy_torch_seeded": True,
                "cudnn_deterministic": True, "cudnn_benchmark": False, "tf32": False,
                "dataloader_worker_seed": "torch generator: seed + 2*task_index + split_index",
                "precision": "float32 encoder and heads; no autocast",
                "limitations": "Exact bitwise reproducibility across hardware/library versions is not guaranteed.",
            },
            "dataset_versions": "See each task. Unavailable upstream revisions are explicitly unknown.",
            "datasets": {},
        }
        supplied = getattr(args, "provenance_manifest", None)
        self.manifest = {}
        if supplied:
            self.provenance["user_provenance_manifest"] = file_identity(supplied)
            self.manifest = json.loads(Path(supplied).read_text())
            if not isinstance(self.manifest.get("tasks", {}), dict):
                raise ValueError("Provenance manifest 'tasks' must be an object.")

        self.encoder = self._load(zeroshot_path).cpu().float().eval()
        if not hasattr(self.encoder, "val_preprocess") or not hasattr(self.encoder, "model"):
            raise TypeError("Zero-shot checkpoint must contain a task_vectors ImageEncoder module.")
        self.base_state = {k: v.detach().clone() for k, v in self.encoder.state_dict().items()}
        self._validate_architecture(self.base_state, zeroshot_path)
        self.expert_states = []
        for task in self.tasks:
            encoder = self._load(expert_paths[task]).cpu().float().eval()
            state = {k: v.detach() for k, v in encoder.state_dict().items()}
            self._validate_architecture(state, expert_paths[task])
            self._validate_state(state, task)
            if _stable_repr(encoder.val_preprocess) != _stable_repr(self.encoder.val_preprocess):
                raise ValueError(f"{task} expert preprocessing differs from zero-shot preprocessing.")
            self.expert_states.append(state)
            del encoder
        self.heads = {task: self._load(path).cpu().float().eval()
                      for task, path in head_paths.items()}
        self.provenance["preprocessing"] = {
            "source": "zero-shot checkpoint's val_preprocess, shared by every candidate/task/split",
            "repr": _stable_repr(self.encoder.val_preprocess),
            "sha256": json_hash(_stable_repr(self.encoder.val_preprocess)),
        }
        self.datasets, self.loaders, self.identities = {}, {}, {}
        self._image_hash_cache = {}
        self._expert_training_ids = {}
        self.heldout_valid = True
        for task in self.tasks:
            print(f"[preflight] Constructing and fingerprinting {task} splits locally.", flush=True)
            self._prepare_task(task)
        # Retain the exact original provenance for compatibility checks against
        # saved validation-only runs. Filtering changes only the test loaders.
        self.provenance["heldout_valid"] = self.heldout_valid
        self.unfiltered_provenance = deepcopy(self.provenance)
        for task in self.tasks:
            self._exclude_validation_duplicates_from_test(task)
        self.heldout_valid = all(info["heldout_valid"] for info in self.provenance["datasets"].values())
        self._image_hash_cache.clear()
        self.encoder.to(self.device)
        self._active_weights = None
        self.provenance["heldout_valid"] = self.heldout_valid

    def _source_identity(self):
        sources = {}
        for path in sorted((self.tv_root / "src").rglob("*.py")):
            sources[str(path.relative_to(self.tv_root))] = file_hash(path)
        revision = None
        try:
            result = subprocess.run(["git", "-C", str(self.tv_root), "rev-parse", "HEAD"],
                                    capture_output=True, text=True, check=True)
            revision = result.stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            pass
        return {"path": str(self.tv_root), "git_revision": revision,
                "source_files_sha256": sources, "source_tree_sha256": json_hash(sources)}

    @staticmethod
    def _package_versions():
        result = {}
        for package in ("torch", "torchvision", "open-clip-torch", "numpy", "Pillow", "scipy"):
            try:
                result[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                result[package] = "unavailable"
        return result

    def _load(self, path):
        # No open_clip factory: loading these modules does not fetch model weights.
        return self.torch.load(str(path), map_location="cpu", weights_only=False)

    def _validate_architecture(self, state, path):
        conv = state.get("model.visual.conv1.weight")
        projection = state.get("model.visual.proj")
        blocks = {key.split(".")[4] for key in state
                  if key.startswith("model.visual.transformer.resblocks.")}
        if (conv is None or tuple(conv.shape) != (768, 3, 32, 32) or
                projection is None or tuple(projection.shape) != (768, 512) or len(blocks) != 12):
            raise ValueError(f"Checkpoint architecture is not expected CLIP ViT-B/32: {path}")

    def _validate_state(self, state, task):
        if set(state) != set(self.base_state):
            raise ValueError(f"Encoder state keys differ for {task}.")
        for key, value in state.items():
            base = self.base_state[key]
            if value.shape != base.shape or value.dtype != base.dtype:
                raise ValueError(f"Incompatible tensor {task}/{key}.")
            if not (value.is_floating_point() or value.is_complex()) and not self.torch.equal(value, base):
                raise ValueError(f"Nonfloating state differs across checkpoints: {task}/{key}.")

    def _prepared(self, task):
        from torchvision.datasets import ImageFolder
        from torch.utils.data import DataLoader
        root = self.data_root / PREPARED_DIRS[task]
        names = json.loads((root / "classnames.json").read_text())
        train = ImageFolder(str(root / "train"), transform=self.encoder.val_preprocess)
        test = ImageFolder(str(root / "test"), transform=self.encoder.val_preprocess)
        if train.class_to_idx != test.class_to_idx or len(names) != len(train.classes):
            raise ValueError(f"Prepared {task} class mapping differs across splits/classnames.json.")
        if any(not folder.startswith(f"{i:03d}_") for i, folder in enumerate(train.classes)):
            raise ValueError(f"Prepared {task} class directories must start with ordered 000_, 001_, ...")
        common = dict(batch_size=self.args.batch_size, num_workers=self.args.num_workers)
        return SimpleNamespace(train_dataset=train, test_dataset=test, classnames=names,
                               train_loader=DataLoader(train, shuffle=True, **common),
                               test_loader=DataLoader(test, shuffle=False, **common))

    def _prepare_task(self, task):
        from src.datasets.registry import get_dataset, split_train_into_train_val
        common = dict(batch_size=self.args.batch_size, num_workers=self.args.num_workers)
        prepared_available = (task in PREPARED_DIRS and
                              (self.data_root / PREPARED_DIRS[task] / "classnames.json").is_file())
        # Auto is explicit in the saved provenance; it never disguises mirrors as upstream data.
        prepared = prepared_available and self.args.dataset_layout in ("auto", "prepared")
        if self.args.dataset_layout == "prepared" and task in PREPARED_DIRS and not prepared:
            raise FileNotFoundError(f"Prepared ImageFolder layout missing for {task}.")
        with _disable_downloads():
            base = self._prepared(task) if prepared else get_dataset(
                task, self.encoder.val_preprocess, location=str(self.data_root), **common)
            if task == "EuroSAT" and not prepared:
                validation = get_dataset("EuroSATVal", self.encoder.val_preprocess,
                                         location=str(self.data_root), **common)
                split_method = "upstream dedicated EuroSAT_splits/val"
            else:
                validation = split_train_into_train_val(
                    base, f"{task}Val", val_fraction=0.1, max_val_samples=5000,
                    seed=0, **common)
                split_method = "upstream random_split(train): 10%, capped 5000, seed=0"
        head = self.heads[task]
        if tuple(head.weight.shape) != (EXPECTED_CLASSES[task], 512):
            raise ValueError(f"Wrong head shape for {task}: {tuple(head.weight.shape)}")
        if len(base.classnames) != EXPECTED_CLASSES[task]:
            raise ValueError(f"Unexpected class count for {task}.")
        task_manifest = self.manifest.get("tasks", {}).get(task, {})
        expected_head_classes = task_manifest.get("head_classnames")
        if expected_head_classes is not None and expected_head_classes != list(base.classnames):
            raise ValueError(f"{task} dataset class order differs from supplied head_classnames.")
        self.provenance["classification_heads"][task].update({
            "shape": list(head.weight.shape), "normalize": getattr(head, "normalize", None),
            "shared_across_splits": True,
            "class_order_provenance": "user manifest verified" if expected_head_classes is not None else
            "class count verified; published head label order assumed, original head class-name metadata unavailable",
        })
        task_info = {
            "layout": "prepared_imagefolder_mirror" if prepared else "upstream_standard",
            "is_canonical_upstream_layout": not prepared,
            "version": task_manifest.get("dataset_version", "unavailable; exact local content fingerprints recorded"),
            "source_revision": task_manifest.get("dataset_revision", "unavailable"),
            "source": task_manifest.get("dataset_source", "local prepared mirror; upstream revision unavailable" if prepared
                                        else "task_vectors dataset classes and local data"),
            "split_method": split_method,
            "classnames": list(base.classnames),
            "classnames_sha256": json_hash(list(base.classnames)),
            "splits": {},
        }
        if prepared:
            task_info["prepared_warning"] = (
                "Prepared JPEG ImageFolder mirror; original byte identity, source revision and "
                "equivalence to expert fine-tuning splits are unavailable unless supplied in manifest. "
                "EuroSAT uses 10% of local train here, rather than upstream dedicated EuroSATVal.")
        for split, wrapper in (("validation", validation), ("test", base)):
            dataset = wrapper.test_dataset
            if len(dataset) == 0:
                raise ValueError(f"Empty {task}/{split} dataset.")
            train_source, eval_source = base.train_dataset, dataset
            while isinstance(train_source, self.torch.utils.data.Subset):
                train_source = train_source.dataset
            while isinstance(eval_source, self.torch.utils.data.Subset):
                eval_source = eval_source.dataset
            train_mapping = getattr(train_source, "class_to_idx", None)
            eval_mapping = getattr(eval_source, "class_to_idx", None)
            if train_mapping is not None and eval_mapping is not None and train_mapping != eval_mapping:
                raise ValueError(f"{task}/{split} class-to-label mapping differs from train.")
            self.datasets[task, split] = dataset
            # Reuse upstream dataset and split, with deterministic worker RNGs.
            # A fresh loader generator is reset before every attempted task.
            loader_seed = self.args.seed + 2 * self.tasks.index(task) + int(split == "test")
            self.loaders[task, split] = self.torch.utils.data.DataLoader(
                dataset, shuffle=False, batch_size=self.args.batch_size,
                num_workers=self.args.num_workers, worker_init_fn=_seed_worker,
                generator=self.torch.Generator().manual_seed(loader_seed))
            identity, sample_ids = self._dataset_identity(dataset, task, split, task_info["layout"])
            self.identities[task, split] = identity
            task_info["splits"][split] = {**identity, "sample_ids": sample_ids}
        validation_ids = set(task_info["splits"]["validation"]["sample_ids"])
        test_ids = set(task_info["splits"]["test"]["sample_ids"])
        overlapping_ids = sorted(validation_ids & test_ids)
        task_info["validation_test_overlap"] = {
            "method": "intersection of exact raw image-byte SHA256 identifiers (before preprocessing)",
            "overlapping_unique_images": len(overlapping_ids),
            "overlap_ids_sha256": json_hash(overlapping_ids),
            "status": "overlap_detected" if overlapping_ids else "no_exact_byte_overlap_detected",
            "limitations": "Does not rule out re-encoded, cropped or otherwise altered duplicates.",
        }
        self._expert_overlap(task, task_manifest, task_info, base)
        valid = not overlapping_ids and task_info["expert_training_overlap"]["test"]["status"] != "overlap_detected"
        task_info["heldout_valid"] = valid
        task_info["validation_interpretation"] = (
            "Search validation; expert-training overlap detected; not clean held-out performance"
            if task_info["expert_training_overlap"]["validation"]["status"] == "overlap_detected" else
            "Search validation; expert-training independence unavailable, not certified clean held-out"
            if task_info["expert_training_overlap"]["validation"]["status"] == "unavailable" else
            "Search validation; supplied expert-training IDs are disjoint under recorded exact-byte check")
        task_info["test_interpretation"] = (
            "Invalid held-out split: recorded validation/test or expert-training overlap; test evaluation disabled"
            if not valid else
            "Held out from MAP search; expert-training independence unavailable, not certified clean held-out"
            if task_info["expert_training_overlap"]["test"]["status"] == "unavailable" else
            "Held out from MAP search; supplied expert-training IDs disjoint under recorded exact-byte check")
        self.heldout_valid = self.heldout_valid and valid
        self.provenance["datasets"][task] = task_info
        if task == "Cars":
            task_info["cars_overlap_caution"] = (
                "CarsVal is carved out of original Cars training data. Published Cars expert training "
                "membership is not established by checkpoint filenames or accuracy gaps. If that expert "
                "used full Cars train, all CarsVal examples overlap. Require checkpoint-bound training "
                "sample IDs/evidence to certify independence; prepared mirrors add ordering/encoding uncertainty.")

    def _exclude_validation_duplicates_from_test(self, task):
        """Derive a deterministic test subset using image identity, never scores.

        Images stay on disk. The same subset is used for every frozen candidate
        and its zero-shot reference; validation membership never changes.
        """
        info = self.provenance["datasets"][task]
        original = info["splits"]["test"]
        validation_ids = set(info["splits"]["validation"]["sample_ids"])
        excluded = [i for i, sample_id in enumerate(original["sample_ids"]) if sample_id in validation_ids]
        if not excluded:
            return
        retained = [i for i, sample_id in enumerate(original["sample_ids"]) if sample_id not in validation_ids]
        if not retained:
            raise ValueError(f"{task}: excluding validation duplicates leaves an empty test subset")
        dataset = self.torch.utils.data.Subset(self.datasets[task, "test"], retained)
        identity, sample_ids = self._dataset_identity(dataset, task, "test", info["layout"])
        identity.pop("split_id")
        identity.update(split_variant="test_excluding_validation_exact_image_duplicates",
                        parent_split_id=original["split_id"])
        identity["split_id"] = json_hash(identity)
        self.datasets[task, "test"] = dataset
        self.identities[task, "test"] = identity
        loader_seed = self.args.seed + 2 * self.tasks.index(task) + 1
        self.loaders[task, "test"] = self.torch.utils.data.DataLoader(
            dataset, shuffle=False, batch_size=self.args.batch_size,
            num_workers=self.args.num_workers, worker_init_fn=_seed_worker,
            generator=self.torch.Generator().manual_seed(loader_seed))
        info["test_exclusion"] = {
            "policy": "Exclude every test example whose exact image identifier occurs in search validation",
            "uses_model_scores": False, "changes_files_on_disk": False,
            "parent_test_split": original,
            "parent_validation_test_overlap": info["validation_test_overlap"],
            "parent_expert_training_test_overlap": deepcopy(info["expert_training_overlap"]["test"]),
            "excluded_examples": len(excluded), "retained_examples": len(retained),
            "excluded_parent_indices": excluded,
            "excluded_sample_ids": [original["sample_ids"][i] for i in excluded],
            "retained_parent_indices_sha256": json_hash(retained),
        }
        info["splits"]["test"] = {**identity, "sample_ids": sample_ids}
        remaining_overlap = sorted(validation_ids.intersection(sample_ids))
        info["validation_test_overlap"] = {
            **info["validation_test_overlap"], "overlapping_unique_images": len(remaining_overlap),
            "overlap_ids_sha256": json_hash(remaining_overlap),
            "status": "overlap_detected" if remaining_overlap else "no_exact_byte_overlap_detected",
        }
        if task in self._expert_training_ids:
            training_ids = self._expert_training_ids[task]
            count = sum(sample_id in training_ids for sample_id in sample_ids)
            info["expert_training_overlap"]["test"] = {
                "status": "overlap_detected" if count else "no_exact_byte_overlap_detected",
                "overlapping_examples": count, "total_examples": len(sample_ids),
            }
        expert_status = info["expert_training_overlap"]["test"]["status"]
        info["heldout_valid"] = not remaining_overlap and expert_status != "overlap_detected"
        info["test_interpretation"] = (
            "Derived test subset with exact validation duplicates excluded; "
            + ("known expert-training overlap remains, test evaluation disabled" if expert_status == "overlap_detected" else
               "expert-training independence unavailable, not certified clean held-out" if expert_status == "unavailable" else
               "supplied expert-training IDs disjoint under the recorded exact-byte check"))
        print(f"[preflight] {task}/test: excluded {len(excluded)} validation-duplicate examples; "
              f"using {len(retained)}/{len(original['sample_ids'])} examples in a recorded derived test subset.", flush=True)

    def _dataset_identity(self, dataset, task, split, layout):
        indices = list(range(len(dataset)))
        source = dataset
        while isinstance(source, self.torch.utils.data.Subset):
            indices = [int(source.indices[index]) for index in indices]
            source = source.dataset
        ids, labels, image_paths = [], [], []
        file_samples = getattr(source, "samples", getattr(source, "_samples", None))
        for index in indices:
            if file_samples is not None:
                sample_path, label = file_samples[index]
                resolved = str(Path(sample_path).resolve(strict=True))
                image_paths.append(resolved)
                if resolved not in self._image_hash_cache:
                    self._image_hash_cache[resolved] = file_hash(resolved)
                digest = self._image_hash_cache[resolved]
            elif hasattr(source, "data"):
                data = source.data[index]
                if self.torch.is_tensor(data):
                    data = data.cpu().numpy()
                data = self.np.ascontiguousarray(data)
                # Include shape/dtype so equal byte strings of different tensors differ.
                digest = hashlib.sha256((str(data.shape) + str(data.dtype)).encode() + data.tobytes()).hexdigest()
                targets = getattr(source, "targets", getattr(source, "labels", None))
                if targets is None:
                    raise TypeError(f"Cannot read labels without evaluation for {type(source)}")
                label = targets[index]
            else:
                raise TypeError(f"Cannot fingerprint {task}: unsupported dataset {type(source)}")
            ids.append("sha256:" + digest)
            labels.append(int(label))
        if min(labels) < 0 or max(labels) >= EXPECTED_CLASSES[task]:
            raise ValueError(f"Labels out of range for {task}/{split}.")
        identity = {
            "task": task, "split": split, "dataset_name": task + ("Val" if split == "validation" else ""),
            "layout": layout, "examples": len(indices), "underlying_dataset_type": type(source).__name__,
            "underlying_indices_sha256": json_hash(indices),
            "ordered_sample_ids_sha256": json_hash(ids), "ordered_labels_sha256": json_hash(labels),
            "preprocessing_sha256": self.provenance["preprocessing"]["sha256"],
        }
        # In upstream DTD/SUN397, the logical test loader reads a directory named
        # 'val'. Preserve that physical location explicitly, without relabeling it.
        source_descriptor = {}
        for field in ("root", "_base_folder", "_images_base_path", "_target_folder",
                      "_annotations_mat_path"):
            value = getattr(source, field, None)
            if value is not None:
                source_descriptor[field] = str(Path(value).expanduser().resolve())
        for field in ("split", "_split", "train"):
            value = getattr(source, field, None)
            if isinstance(value, (str, int, bool)):
                source_descriptor[field] = value
        if image_paths:
            source_descriptor["sample_paths_common_directory"] = os.path.commonpath(
                [str(Path(path).parent) for path in image_paths])
        identity["physical_source"] = source_descriptor
        identity["split_id"] = json_hash(identity)
        return identity, ids

    def _expert_overlap(self, task, manifest, info, base):
        expert_sha = self.provenance["expert_checkpoints"][task]["sha256"]
        supplied_ids = manifest.get("expert_training_sample_ids")
        full_train = manifest.get("expert_training_split") == "full_local_train"
        evidence = manifest.get("expert_training_evidence")
        bound_sha = manifest.get("expert_checkpoint_sha256")
        if (supplied_ids is not None or full_train) and (bound_sha != expert_sha or not evidence):
            raise ValueError(f"{task}: training provenance must include matching expert_checkpoint_sha256 and evidence.")
        if full_train:
            _, supplied_ids = self._dataset_identity(base.train_dataset, task, "expert_training", info["layout"])
        if supplied_ids is not None:
            if not isinstance(supplied_ids, list) or any(not isinstance(x, str) or
                    not re.fullmatch(r"sha256:[0-9a-f]{64}", x) for x in supplied_ids):
                raise ValueError(f"{task}: expert_training_sample_ids must be sha256:<64 lowercase hex> strings.")
            training = set(supplied_ids)
            self._expert_training_ids[task] = training
            checks = {}
            for split in ("validation", "test"):
                ids = info["splits"][split]["sample_ids"]
                count = sum(sample_id in training for sample_id in ids)
                checks[split] = {"status": "overlap_detected" if count else "no_exact_byte_overlap_detected",
                                 "overlapping_examples": count, "total_examples": len(ids)}
            info["expert_training_overlap"] = {
                **checks, "evidence": evidence, "checkpoint_sha256": bound_sha,
                "training_sample_ids_sha256": json_hash(sorted(training)),
                "scope": "This task's corresponding fine-tuned expert; cross-task training provenance unavailable.",
                "limitations": "User-supplied membership and byte identity; no perceptual duplicate check.",
            }
        else:
            info["expert_training_overlap"] = {
                "validation": {"status": "unavailable", "overlapping_examples": None},
                "test": {"status": "unavailable", "overlapping_examples": None},
                "reason": "No checkpoint-bound expert-training membership/evidence supplied.",
                "scope": "This task's corresponding fine-tuned expert; cross-task training provenance unavailable.",
            }

    def split_identity(self, task, split):
        return dict(self.identities[task, split])

    def _set_weights(self, weights):
        key = None if weights is None else tuple(float(w) for w in weights)
        if key == self._active_weights:
            return
        if key is None:
            state = self.base_state
        else:
            if (len(key) != len(self.tasks) or any(not math.isfinite(w) or w < 0 for w in key)
                    or abs(sum(key) - 1.0) > 1e-10):
                raise ValueError(f"Expected full convex simplex weights in task order, got {weights}")
            state = {}
            with self.torch.no_grad():
                for name, base in self.base_state.items():
                    if base.is_floating_point() or base.is_complex():
                        merged = self.torch.zeros_like(base)
                        for weight, expert in zip(key, self.expert_states):
                            if weight:
                                merged.add_(expert[name], alpha=weight)
                        state[name] = merged
                    else:
                        state[name] = base
        self.encoder.load_state_dict(state, strict=True)
        self.encoder.eval()
        self._active_weights = key

    def evaluate(self, weights, task, split):
        if split not in ("validation", "test") or task not in self.tasks:
            raise ValueError(f"Unsupported task/split: {task}/{split}")
        if split == "test" and not self.provenance["datasets"][task]["heldout_valid"]:
            raise ValueError(f"{task} test split failed recorded overlap checks.")
        start, started_at = time.perf_counter(), _utcnow()
        correct, total = 0, 0
        head = self.heads[task]
        try:
            self._set_weights(weights)
            head.to(self.device)
            model = self.ImageClassifier(self.encoder, head).eval()
            loader_seed = self.args.seed + 2 * self.tasks.index(task) + int(split == "test")
            self.loaders[task, split].generator.manual_seed(loader_seed)
            with self.torch.inference_mode():
                for batch in self.loaders[task, split]:
                    batch = self.maybe_dictionarize(batch)
                    images = batch["images"].to(self.device, non_blocking=True)
                    labels = batch["labels"].to(self.device, non_blocking=True)
                    logits = model(images)
                    if not self.torch.isfinite(logits).all().item():
                        raise ValueError("Nonfinite classifier logits.")
                    correct += int((logits.argmax(dim=1) == labels).sum().item())
                    total += int(labels.numel())
            if total != len(self.datasets[task, split]):
                raise RuntimeError(f"Evaluated {total} examples, expected {len(self.datasets[task, split])}.")
        except KeyboardInterrupt as exc:
            exc.partial = {"correct": correct, "total": total,
                           "seconds": time.perf_counter() - start,
                           "started_at": started_at, "completed_at": _utcnow()}
            raise
        except Exception as exc:
            raise EvaluationError(f"{type(exc).__name__}: {exc}", correct=correct, total=total,
                                  seconds=time.perf_counter() - start, started_at=started_at) from exc
        finally:
            head.cpu()
        result = {"accuracy": correct / total, "correct": correct, "total": total,
                  "seconds": time.perf_counter() - start, "started_at": started_at,
                  "completed_at": _utcnow()}
        print(f"[evaluate] {task}/{split}: {correct}/{total} = {result['accuracy']:.6f} "
              f"({result['seconds']:.1f}s)", flush=True)
        return result

    def close(self):
        self.encoder.cpu()
        for head in self.heads.values():
            head.cpu()
