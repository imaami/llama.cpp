#!/usr/bin/env python3
"""Convert a Looped Qwen3.8-27B gated-workspace checkpoint into a llama.cpp sidecar."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from safetensors import safe_open

ROOT = Path(__file__).resolve().parent
if "NO_LOCAL_GGUF" not in os.environ:
    sys.path.insert(1, str(ROOT / "gguf-py"))
import gguf


RELEASE = "https://huggingface.co/sliderforthewin/Looped-Qwen3.8-27B"
V31_SHA256 = "f2f8e31f596384ce7ce04aba43aac76d0215a3db48dd9e9393b0cf42fd1ec1f6"
RELEASE_REV = "121768407da1c98dc883dc5b2390cfaa06d234a3"
N_EMBD = 5120
N_K_HEAD, N_V_HEAD, HEAD_DIM = 16, 48, 128


def read_config(path: Path) -> dict:
    config = json.loads(path.read_text(encoding="utf-8"))
    if config["version"] != 2:
        raise ValueError(f"unsupported checkpoint version {config['version']}")
    loop = config["loop_config"].copy()
    required = {
        "mode": "gated_workspace", "lora_targets": "routing_and_out",
        "per_pass_conditioning": True, "fp32_lora_eval": False, "enable_dflash_bridges": False,
        "core_start": 24, "core_end": 40, "coda_lora_layers": 12,
    }
    for key, value in required.items():
        if loop.get(key) != value:
            raise ValueError(f"expected {key}={value!r}, got {loop.get(key)!r}")
    loop["trained_passes"] = config["T_max"]
    for key in ("entry_rank", "mixer_rank", "lora_rank", "coda_lora_rank", "max_passes", "trained_passes"):
        if type(loop[key]) is not int or not 1 <= loop[key] <= 0xFFFFFFFF:
            raise ValueError(f"invalid {key}: {loop[key]!r}")
    if loop["trained_passes"] > loop["max_passes"] or not math.isfinite(loop["lora_alpha"]):
        raise ValueError("invalid checkpoint pass limit or LoRA scale")
    return loop


def tensor_shapes(loop: dict) -> dict[str, tuple[int, ...]]:
    # Dimensions are those of the released Qwen3.8-27B base before folding or quantization.
    d, slots = N_EMBD, loop["max_passes"] - 1
    tensors = {
        "workspace_entry.entry_a": (loop["entry_rank"], 2 * d),
        "workspace_entry.entry_b": (d, loop["entry_rank"]),
        "workspace_entry.norm_a.weight": (d,), "workspace_entry.norm_s.weight": (d,),
    }
    for gate in ("g_state", "g_mix"):
        for suffix, shape in (("base", (d,)), ("pass", (slots, d)), ("rem", (slots, d))):
            tensors[f"workspace_entry.{gate}_{suffix}"] = shape
    for layer in range(loop["core_start"], loop["core_end"] + loop["coda_lora_layers"]):
        in_core = layer < loop["core_end"]
        if in_core:
            prefix = f"core_steps.{layer - loop['core_start']}"
            mixer = {"mix_a": (loop["mixer_rank"], d), "mix_b": (d, loop["mixer_rank"]), "norm.weight": (d,),
                     "gamma": (d,), "delta_kappa": (d,), "gamma_pass": (slots, d), "gamma_rem": (slots, d),
                     "dkappa_pass": (slots, d), "dkappa_rem": (slots, d)}
            tensors.update({f"{prefix}.mixer.{k}": v for k, v in mixer.items()})
            prefix += ".layer"
        else:
            prefix = f"coda.{layer - loop['core_end']}"
        rank = loop["lora_rank"] if in_core else loop["coda_lora_rank"]
        dims = {"mlp.up_proj": (d, 17408), "mlp.down_proj": (17408, d)}
        if (layer + 1) % 4 == 0:
            dims.update({"self_attn.q_proj": (d, 12288), "self_attn.k_proj": (d, 1024),
                         "self_attn.v_proj": (d, 1024), "self_attn.o_proj": (6144, d)})
        else:
            dims.update({"linear_attn.in_proj_qkv": (d, 10240), "linear_attn.in_proj_a": (d, 48),
                         "linear_attn.in_proj_b": (d, 48), "linear_attn.out_proj": (6144, d)})
        for name, (n_in, n_out) in dims.items():
            p = f"{prefix}.{name}"
            tensors[p + ".lora_a"] = (rank, n_in)
            tensors[p + ".lora_b"] = (n_out, rank)
            if in_core:
                tensors[p + ".pass_delta"] = tensors[p + ".rem_delta"] = (slots, rank)
    return tensors


def ggml_head_order(name: str, tensor: np.ndarray) -> np.ndarray:
    # The GGUF base uses tiled GDN V heads. Match _LinearAttentionVReorderBase
    # in conversion/qwen.py; the LoRA operates on activations before the base's Hadamard.
    def indices(width: int) -> np.ndarray:
        return np.arange(N_V_HEAD * width).reshape(N_K_HEAD, N_V_HEAD // N_K_HEAD, width).swapaxes(0, 1).ravel()

    if name.endswith(".linear_attn.in_proj_qkv.lora_b"):
        qk = 2 * N_K_HEAD * HEAD_DIM
        return np.concatenate((tensor[:qk], tensor[qk:][indices(HEAD_DIM)]))
    if name.endswith((".linear_attn.in_proj_a.lora_b", ".linear_attn.in_proj_b.lora_b")):
        return tensor[indices(1)]
    if name.endswith(".linear_attn.out_proj.lora_a"):
        return tensor.take(indices(HEAD_DIM), axis=1)
    return tensor


def convert(checkpoint: Path, config: Path, output: Path) -> None:
    if output.resolve() in (checkpoint.resolve(), config.resolve()):
        raise ValueError("output would overwrite an input file")
    loop = read_config(config)
    shapes = tensor_shapes(loop)
    digest = hashlib.sha256()
    with checkpoint.open("rb") as src:
        for chunk in iter(lambda: src.read(4 * 1024 * 1024), b""):
            digest.update(chunk)

    with TemporaryDirectory(dir=output.parent) as tmp, safe_open(checkpoint, framework="numpy") as src:
        path = Path(tmp) / "adapter.gguf"
        writer = gguf.GGUFWriter(path, "qwen35")
        writer.add_type(gguf.GGUFType.ADAPTER)
        writer.add_name("Looped Qwen3.8-27B")
        writer.add_string(gguf.Keys.Adapter.TYPE, "looped_qwen38")
        writer.add_uint32("adapter.loop.version", 1)
        writer.add_uint32("adapter.loop.gdn_key_heads", N_K_HEAD)
        writer.add_uint32("adapter.loop.gdn_value_heads", N_V_HEAD)
        writer.add_uint32("adapter.loop.gdn_head_dim", HEAD_DIM)
        writer.add_string("adapter.loop.source_sha256", digest.hexdigest())
        for key in ("core_start", "core_end", "max_passes", "trained_passes", "entry_rank", "mixer_rank",
                    "lora_rank", "coda_lora_rank", "coda_lora_layers"):
            writer.add_uint32(f"adapter.loop.{key}", loop[key])
        writer.add_float32("adapter.loop.lora_alpha", loop["lora_alpha"])
        if digest.hexdigest() == V31_SHA256:
            writer.add_version("3.1")
            writer.add_author("Jason Titus")
            writer.add_source_repo_url(RELEASE)
            writer.add_source_url(f"{RELEASE}/blob/{RELEASE_REV}/v3.1/ckpt_200.safetensors")
            writer.add_license("mit")
            writer.add_string("adapter.loop.license_notice", (ROOT / "licenses/LICENSE-looped-qwen38").read_text())

        keys = set(src.keys())
        if keys != shapes.keys():
            missing, extra = sorted(shapes.keys() - keys), sorted(keys - shapes.keys())
            raise ValueError(f"tensor set mismatch: missing {missing}, extra {extra}")
        for name in sorted(keys):
            tensor = src.get_tensor(name)
            if tensor.dtype != np.float32 or tensor.shape != shapes[name]:
                raise ValueError(f"{name}: expected F32 {shapes[name]}, got {tensor.dtype} {tensor.shape}")
            writer.add_tensor(name, ggml_head_order(name, tensor))
        try:
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
        finally:
            writer.close()
        path.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="gated-workspace .safetensors checkpoint")
    parser.add_argument("--config", type=Path, help="checkpoint JSON (default: same basename as checkpoint)")
    parser.add_argument("--outfile", "-o", type=Path, required=True, help="output GGUF adapter")
    args = parser.parse_args()
    convert(args.checkpoint, args.config or args.checkpoint.with_suffix(".json"), args.outfile)
