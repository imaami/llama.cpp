# Looped Bonsai 2.5

Load the Looped-Qwen3.8-27B v3.1 checkpoint alongside the original Ternary-Bonsai-2.5-27B GGUF. Both files stay separate. The same executable can load ordinary Bonsai and Inkling.

## Run

With a converted adapter, add these arguments to your usual `llama-server` or `llama-cli` command. This selects the two-pass configuration the adapter authors evaluated on ternary Bonsai.

```sh
--loop-adapter Looped-Qwen3.8-27B-v3.1.gguf --loop-passes 2 --loop-cd-omega 0.25
```

For a base GGUF with the embedded MTP head, keep `--spec-type draft-mtp --spec-draft-n-max 1` if desired. The external adapter contains the loop weights. Drafting uses the head embedded in the base GGUF. The separately calibrated MLX draft head is a different checkpoint.

| Option | Meaning |
| --- | --- |
| `--loop-adapter FILE` | Load the adapter at model initialization. Omit to run the base model. |
| `--loop-passes N` | Total core visits, including the ordinary first visit. v3.1 supports 1–4 and defaults to 3. A single visit uses the base graph. |
| `--loop-cd-omega F` | Hidden-state contrast strength. Defaults to 0 at one or two visits, 0.15 at three or four. Zero disables contrast. |
| `--loop-cd-ref prev\|first` | Compare the final visit with the previous or first visit. Defaults to `prev`. They coincide at two visits. |

## Verify the running target

Query the model's `llama-server` instance after a request has produced a token. The read-only endpoint works at any log verbosity and leaves a sleeping model asleep.

```sh
curl -fsS http://127.0.0.1:8080/props | jq '{is_sleeping, loop_adapter}'
```

For two passes on Bonsai 2.5, expect `passes: 2`, `logical_trunk_layers: 80` and `evaluated: true`. The execution flag becomes true after the target completes a graph containing all 16 repeated-layer mixers. Startup warmup or an inference probe can set it before your first request. The embedded MTP head runs a separate graph. At one pass the adapter configuration is present and `evaluated` stays false. The field is null when the sidecar is absent or the target is asleep.

At normal server verbosity the startup line includes the sidecar path and effective pass count. For older builds without the `loop_adapter` field, add `--log-verbosity 4` to the launch command. Look for `llama_loop_adapter_load: core [24,40), 2 passes` and `expand_loop_layers: 2 passes through layers [24, 40), 80 logical trunk layers`. The earlier GGUF summary describes the physical model before expansion.

## Convert the published checkpoint

Run the following in the repository root with the `gguf-py` dependencies, NumPy and safetensors installed.

```sh
release=https://huggingface.co/sliderforthewin/Looped-Qwen3.8-27B/resolve/121768407da1c98dc883dc5b2390cfaa06d234a3/v3.1
curl -fL "$release/ckpt_200.json" -o ckpt_200.json
curl -fL "$release/ckpt_200.safetensors" -o ckpt_200.safetensors
python3 convert_looped_qwen_to_gguf.py ckpt_200.safetensors -o Looped-Qwen3.8-27B-v3.1.gguf
```

The release has 682 F32 tensors. The converter permutes the Gated DeltaNet projections into the head order used by llama.cpp and preserves the parameter values. The resulting file is 251,470,048 bytes, with SHA-256 `97d7439933728fd5c279b03d8da4d80ecc8e1566a049db68551543d48985021c`.

## Context and device memory

Each additional pass visits physical layers 24–39 again. The 16 visits share the original weights, but need four more full-attention KV caches and twelve more Gated DeltaNet and convolution states. The low-rank projections run in the base model’s original activation space, including when the ternary matrix multiply uses a Hadamard rotation. Use the default layer split for offload. Tensor-parallel split is unsupported for this adapter.

For one sequence on the official PTQ1_0 MTP GGUF, Q8_0 keys and values use 2,176 bytes per token per full-attention layer. These figures include the target and a full-window embedded MTP context. Model weights, sidecar, recurrent state, compute buffers and Vulkan allocations are additional.

| Configured context | One visit, 16 target + 1 draft layer | Two visits, 20 target + 1 draft layer |
| ---: | ---: | ---: |
| 131,072 tokens | 4.516 GiB | 5.578 GiB |
| 262,144 tokens | 9.031 GiB | 11.156 GiB |

At 262,144 tokens the two-pass KV allocation plus the roughly 5.8 GiB base already exceeds 16 GiB. A limited draft window reduces only the draft contribution. The extra target KV per pass is 1.0625 GiB at 131,072 or 2.125 GiB at 262,144.

See the [reference implementation and benchmark configurations](https://github.com/jasontitus/loopedqwen) and the [released weights](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-27B/tree/121768407da1c98dc883dc5b2390cfaa06d234a3/v3.1).
