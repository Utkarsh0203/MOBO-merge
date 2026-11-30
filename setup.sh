#!/bin/bash

# conda create -n bayopt python=3.10 -y
# conda activate bayopt
# env updated for qwen, using now as bayopt-qwen
uv pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu126
uv pip install gpytorch botorch
uv pip install transformers==4.57.3 tokenizers==0.22.1 datasets sentencepiece matplotlib
uv pip install -U "huggingface_hub[cli]==0.36.0"
uv pip install hf_transfer
uv pip install accelerate lm_eval==0.4.9.2 langdetect immutabledict mergekit pydantic==2.10.6
uv pip install "vllm==0.10.1"
uv pip install pydantic==2.10.6
uv pip install mergekit==0.1.4
conda install ipykernel --update-deps --force-reinstall -y

# # for clip:
# uv pip install --no-deps open_clip_torch ftfy      # got open_clip_torch 3.3.0
# uv pip install --no-deps open_clip_torch==2.0.2    # downgraded after 3.3.0 failed
