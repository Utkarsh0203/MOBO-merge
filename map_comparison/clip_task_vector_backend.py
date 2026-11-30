"""Named evaluator for CLIP ViT-B/32 and ViT-B/16 task-vector experiments.

Dataset preparation, split fingerprints, classification heads and evaluation
come directly from the existing clip_map_backend.py. Only architecture checks,
checkpoint compatibility and task-vector arithmetic are specialized here.
"""
from pathlib import Path
import pickle

from clip_map_backend import Backend
from clip_task_vector_search import coefficients, merge_task_vectors


class TaskVectorBackend(Backend):
    merges_performed = 0

    def __init__(self, args, tasks):
        if args.model not in ("ViT-B-32", "ViT-B-16"):
            raise ValueError(f"Unsupported CLIP model: {args.model}")
        super().__init__(args, tasks)
        self.torch.use_deterministic_algorithms(True)
        label = {"ViT-B-32": "ViT-B/32", "ViT-B-16": "ViT-B/16"}[args.model]
        self.provenance["model"] = f"CLIP {label} (OpenAI, task_vectors whole-module checkpoints)"
        self.provenance["merge"] = "base + sum(c_i * (expert_i - base)); independent c_i in [0,1]; FP32"
        self.provenance["evaluation_rng_policy"]["deterministic_algorithms"] = True
        self.provenance["execution"] = {
            "device": str(self.device), "batch_size": args.batch_size, "num_workers": args.num_workers,
            "torch_cuda": self.torch.version.cuda,
            "gpu": self.torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else None,
        }
        if not self.heldout_valid:
            self.close()
            raise ValueError("The common test split failed the dataset overlap checks")

    def _validate_architecture(self, state, path):
        patch = {"ViT-B-32": 32, "ViT-B-16": 16}[self.args.model]
        conv = state.get("model.visual.conv1.weight")
        projection = state.get("model.visual.proj")
        position = state.get("model.visual.positional_embedding")
        blocks = {key.split(".")[4] for key in state
                  if key.startswith("model.visual.transformer.resblocks.")}
        if (conv is None or tuple(conv.shape) != (768, 3, patch, patch) or
                projection is None or tuple(projection.shape) != (768, 512) or len(blocks) != 12 or
                position is None or tuple(position.shape) != ((224 // patch) ** 2 + 1, 768)):
            raise ValueError(f"Checkpoint architecture does not match {self.args.model}: {path}")

    def _load(self, path):
        # The released ViT-B/16 Cars expert is a plain protocol-4 pickle.
        # This is the same trusted-local-file fallback used in BayOpt's loader.
        try:
            return self.torch.load(str(path), map_location="cpu", weights_only=False)
        except RuntimeError as error:
            if "magic number" not in str(error).lower():
                raise
            with Path(path).open("rb") as handle:
                return pickle.load(handle)


    def _set_weights(self, weights):
        key = None if weights is None else tuple(coefficients(weights, len(self.tasks)))
        if key == self._active_weights:
            return
        with self.torch.no_grad():
            state = self.base_state if key is None else merge_task_vectors(
                self.base_state, self.expert_states, key)
            self.encoder.load_state_dict(state, strict=True)
        self.encoder.eval()
        self._active_weights = key
        if key is not None:
            self.merges_performed += 1

    def evaluate(self, weights, task, split):
        before = self.merges_performed
        result = super().evaluate(weights, task, split)
        result["encoder_merges_performed"] = self.merges_performed - before
        return result
