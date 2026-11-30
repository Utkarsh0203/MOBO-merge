import argparse, torch, os, shutil

# Keep HF caches on the large /workspace volume by default (must be set before importing transformers)
HF_HOME = os.environ.setdefault("HF_HOME", "/workspace/.cache/huggingface")
HF_HUB_CACHE = os.environ.setdefault("HF_HUB_CACHE", os.path.join(HF_HOME, "hub"))
TRANSFORMERS_CACHE = os.environ.setdefault("TRANSFORMERS_CACHE", os.path.join(HF_HOME, "transformers"))

from transformers import AutoModelForCausalLM, AutoTokenizer

# CRITICAL: Set HuggingFace cache to workspace volume (not container disk)
os.environ['HF_HOME'] = '/workspace/.cache/huggingface'
os.environ['TRANSFORMERS_CACHE'] = '/workspace/.cache/huggingface/transformers'
os.environ['HF_HUB_CACHE'] = '/workspace/.cache/huggingface/hub'

# Default HF IDs
DEFAULT_MODELS = {
    "base": "meta-llama/Llama-3.1-8B",
    "instruct": "meta-llama/Llama-3.1-8B-Instruct",
    "nvmath": "nvidia/OpenMath2-Llama3.1-8B",
    "codej": "tokyotech-llm/Llama-3.1-Swallow-8B-v0.5",
}
# DEFAULT_MODELS = {
#     "base": "Qwen/Qwen3-4B-Base",
#     "instruct2507": "Qwen/Qwen3-4B-Instruct-2507",
#     "ohcode": "OpenHands/CodeScout-4B",
#     "math": "prithivMLmods/Draconis-Qwen3_Math-4B-Preview",
# }


def _sanitize_generation_config(gen):
    # If sampling is disabled, unset sampling-only knobs to pass strict validation
    if getattr(gen, "do_sample", False) is False:
        for k in ["temperature", "top_p", "top_k", "typical_p", "penalty_alpha",
                  "epsilon_cutoff", "eta_cutoff"]:
            if hasattr(gen, k):
                setattr(gen, k, None)
    # Optional: ensure deterministic defaults
    if hasattr(gen, "temperature") and gen.temperature == 0:
        gen.temperature = None
    return gen

def _clear_hf_cache():
    for cache_dir in {HF_HUB_CACHE, TRANSFORMERS_CACHE}:
        if os.path.exists(cache_dir):
            print(f"[Cleanup] Removing cache folder {cache_dir}")
            shutil.rmtree(cache_dir, ignore_errors=True)


def save_fp16(hf_id: str, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    print(f"[Cache] {hf_id}  ->  {out_dir}")
    tok = AutoTokenizer.from_pretrained(hf_id, use_fast=True, trust_remote_code=True)
    tok.save_pretrained(out_dir)
    model = AutoModelForCausalLM.from_pretrained(
        hf_id,
        dtype=torch.float16,
        low_cpu_mem_usage=True,
        device_map="cuda:0",
        trust_remote_code=True,
    )
    if hasattr(model, "generation_config") and model.generation_config is not None:
        model.generation_config = _sanitize_generation_config(model.generation_config)

    model.save_pretrained(out_dir, safe_serialization=True)  # .safetensors
    print("[Done]")
    _clear_hf_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_root", default="./models/llama3_8B/", help="Where to save models")
    args = ap.parse_args()

    for name, hf_id in DEFAULT_MODELS.items():
        save_fp16(hf_id, os.path.join(args.out_root, name))
