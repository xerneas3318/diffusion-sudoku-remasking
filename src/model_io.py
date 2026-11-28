"""Load a trained masked-diffusion (MDM) checkpoint + tokenizer.

We build directly on HKUNLP/diffusion-vs-ar (arXiv 2410.14157): the model is a GPT-2 backbone
with the causal mask removed (bidirectional denoiser) wrapped in their ``DiffusionModel``. Point
``DIFFVSAR_ROOT`` at a clone of that repo (default ~/genai/diffusion-vs-ar). This keeps our weight
layout and forward pass byte-for-byte identical to the training code, so decoding is faithful.
"""
from __future__ import annotations

import os
import sys
import torch

DIFFVSAR_ROOT = os.environ.get(
    "DIFFVSAR_ROOT", os.path.expanduser("~/genai/diffusion-vs-ar")
)
_SRC = os.path.join(DIFFVSAR_ROOT, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)


def load_model_and_tokenizer(checkpoint_dir: str, model_cfg_dir: str | None = None,
                             device: str = "cuda"):
    """Return (diffusion_model, tokenizer). ``checkpoint_dir`` holds pytorch_model.bin + config."""
    from transformers import AutoConfig, AutoModelForCausalLM
    from llmtuner.tuner.core.custom_tokenizer import CustomTokenizer
    from llmtuner.tuner.mdm.model import DiffusionModel

    cfg_src = model_cfg_dir or checkpoint_dir
    tokenizer = CustomTokenizer.from_pretrained(cfg_src)
    config = AutoConfig.from_pretrained(cfg_src, trust_remote_code=True)

    base = AutoModelForCausalLM.from_config(config)
    model = DiffusionModel(base, config, diffusion_args=None)

    bin_path = os.path.join(checkpoint_dir, "pytorch_model.bin")
    state = torch.load(bin_path, map_location="cpu")
    missing, unexpected = model.load_state_dict(state, strict=False)
    # DiffusionModel aliases wte/lm_head under several names; a few duplicate keys are expected.
    hard_missing = [k for k in missing if not any(
        k.startswith(p) for p in ("embed_tokens", "denoise_model", "lm_head"))]
    if hard_missing:
        raise RuntimeError(f"Unexpected missing weights: {hard_missing[:8]}")

    model.to(device).eval()
    return model, tokenizer


@torch.no_grad()
def forward_logits(model, xt: torch.Tensor, attention_mask: torch.Tensor | None = None):
    """One denoiser forward pass with the same +1 position shift the training code uses."""
    if attention_mask is None:
        attention_mask = torch.ones_like(xt)
    t_dummy = torch.zeros(xt.size(0), device=xt.device, dtype=torch.long)
    logits = model(xt, t_dummy, attention_mask=attention_mask)
    logits = torch.cat([logits[:, 0:1], logits[:, :-1]], dim=1)  # predict pos i from state i-1
    return logits
