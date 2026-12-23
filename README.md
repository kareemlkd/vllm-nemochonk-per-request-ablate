# vllm-nemochonk-per-request-ablate

Zero-reload, per-request low-rank activation-space projection for Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`) in vLLM V1. Serves both stock and direction-projected requests concurrently from a single running container using only a ~1 MiB safetensors delta (zero 59 GiB checkpoint duplication).

- **Patch-only release:** No model weights are included.
- **Opt-in & env-gated:** When `VLLM_ML5_ABLATE` is unset, the patch is a complete runtime no-op.
- **Zero extra graphs or reloads:** One set of captured `FULL` / `PIECEWISE` CUDA graphs serves stock, projected, and mixed concurrent batches.

## Overview & Mechanism

Standard weight-space editing applies:

$$W' = (I - B_b \operatorname{diag}(s_b) B_b^\top) W$$

to every dense residual writer of decoder blocks $b \in \{8..35\}$ (28 blocks, 72 dense residual writers: attention `wo`, dense `w2`, MoE `shared_experts.w2`, and MoE `routed_expert_up_proj`), leaving MXFP4 routed experts, vision encoder, and MTP drafter untouched.

By linearity and associativity, this patch applies the mathematically equivalent rank-3 projection in FP32 activation space:

$$y \leftarrow y - m \cdot \big((y \, B_b) \odot s_b\big) B_b^\top$$

where $m \in \{0.0, 1.0\}^{[T, 1]}$ is a per-token mask:

1. **Fused Triton kernel (`wide_residual.py`):** Projects `update` (and MoE `extra_update`) inside `_fused_wide_read_rms_norm_kernel` while values are already in FP32 registers before writing to the 3 wide residual streams — **0 extra kernel launches**, **0 extra HBM passes**, and an on-device `if ablate_m != 0.0:` skip so stock tokens avoid loading `B` and `s`.
2. **CUDA-graph & MTP safe (`model.py`, `model_runner.py`):** Pre-allocates a static `persistent=False` GPU buffer `ablate_mask` of shape `[max_num_batched_tokens, 1]` updated in-place (`.zero_()`, `.fill_(1.0)`, or `async_tensor_h2d`) before `FULL` graph replay and `PIECEWISE`/eager forward calls. Per-request flags are expanded across every scheduled token via `query_start_loc_np` (prefill chunks, decode tokens, and MTP speculative verification tokens). No Python branching on runtime mask values inside compiled/captured forward passes.
3. **Hybrid prefix-cache isolation (`input_processor.py`):** When `ablate: true` is passed to `/v1/chat/completions` or `/v1/completions`, `cache_salt` is deterministically suffixed with `|ablate=1` before block hashing, isolating both SparseMQA KV blocks and GDP/Mamba recurrent-state checkpoints while keeping both caches warm simultaneously.
4. **OpenAI API surface (`chat_completion/protocol.py`, `completion/protocol.py`):** Adds top-level `ablate: bool = False`, forwarded through `sampling_params.extra_args["ablate"]`.

## Files

| File | Description |
|---|---|
| `0015-nemochonk-per-request-ablate.patch` | Python-only unified diff (~24 KB, LF, `--fuzz=0`) targeting 6 vLLM V1 files |
| `llama-swap-snippet.yaml` | Scrubbed `llama-swap` configuration snippet using `filters.setParamsByID` |
| `README.md` | Architecture notes, build steps, and verification/benchmark tables |
| `LICENSE` | Apache License 2.0 |

## Setup & Build

### 1. Download only the ~1 MiB delta file

Do **not** download the consolidated checkpoint shards. Fetch only `abliteration_edit.safetensors` (56 FP32 tensors: `B.8`..`B.35` shape `[3072, 3]`, `s.8`..`s.35` shape `[3]`, `s = 1.15`):

```bash
hf download OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored \
  --include "abliteration_edit.safetensors" \
  --local-dir /path/to/ablate-delta
```

### 2. Apply the patch and build a separate Docker tag

Place `0015-nemochonk-per-request-ablate.patch` into the `patches/` directory of [`willyb23/NemoChonk-Nano-95B-RTX-PRO-6000-vLLM`](https://huggingface.co/willyb23/NemoChonk-Nano-95B-RTX-PRO-6000-vLLM) and build under a new tag so your base `vllm-nemochonk:latest` image remains unchanged:

```bash
cp 0015-nemochonk-per-request-ablate.patch /path/to/vllm-nemochonk/patches/
docker build -t vllm-nemochonk:ablate /path/to/vllm-nemochonk
```

The patch applies cleanly with `patch -p1 --fuzz=0` and modifies Python files only:
- `vllm/entrypoints/openai/chat_completion/protocol.py`
- `vllm/entrypoints/openai/completion/protocol.py`
- `vllm/v1/engine/input_processor.py`
- `vllm/models/mistral/mistral_large5/nvidia/wide_residual.py`
- `vllm/models/mistral/mistral_large5/nvidia/model.py`
- `vllm/v1/worker/gpu/model_runner.py`

### 3. Run the server

Bind-mount `abliteration_edit.safetensors` read-only and set `VLLM_ML5_ABLATE=/models/abliteration_edit.safetensors`:

```bash
docker run --rm --name vllm-mistral5-nano \
  --gpus all --shm-size 32g \
  -e CUDA_DEVICE_ORDER=PCI_BUS_ID \
  -e CUDA_VISIBLE_DEVICES=GPU-<YOUR-GPU-UUID> \
  -e HF_HUB_OFFLINE=1 \
  -e VLLM_ML5_GDP=mxfp8 \
  -e VLLM_ML5_ABLATE=/models/abliteration_edit.safetensors \
  -v /path/to/hf-cache:/root/.cache/huggingface:ro \
  -v /path/to/ablate-delta/abliteration_edit.safetensors:/models/abliteration_edit.safetensors:ro \
  -p 127.0.0.1:8000:8000 \
  vllm-nemochonk:ablate \
  /root/.cache/huggingface/hub/models--mistralai--NemoChonk-Nano-95B-A7B-Preview/snapshots/<SNAPSHOT_REV> \
  --served-model-name nemochonk-nano-95b \
  --tokenizer-mode mistral --config-format mistral --load-format mistral \
  --reasoning-parser mistral --tool-call-parser mistral --enable-auto-tool-choice \
  --enable-prefix-caching --max-model-len 524288 --kv-cache-dtype bfloat16 \
  --max-num-seqs 32 --gpu-memory-utilization 0.90 --moe-backend b12x \
  --compilation-config '{"max_prefill_cudagraph_capture_tokens":8192}' \
  --speculative-config '{"method":"mtp","num_speculative_tokens":2,"draft_lm_head_quantization":"nvfp4"}'
```

Clients can then send `"ablate": true` (or `false`/omitted for stock) on `/v1/chat/completions` and `/v1/completions`. See `llama-swap-snippet.yaml` for exposing two virtual model IDs (`mistral-5-nano` and `mistral-5-nano-abliterated`) on the same container via `filters.setParamsByID`.

## Verification & Benchmarks

Measured on a single **RTX PRO 6000 Blackwell Workstation Edition (96 GB, `sm_120`)** with `--moe-backend b12x`, `VLLM_ML5_GDP=mxfp8`, `--kv-cache-dtype bfloat16`, `--max-model-len 524288`, `FULL_AND_PIECEWISE` CUDA graphs (`max_prefill_cudagraph_capture_tokens=8192`), and MTP (`num_speculative_tokens=2`, `draft_lm_head_quantization=nvfp4`).

### Unit Precision Checks (in-container GPU)

| Check | Result |
|---|---|
| `abliteration_edit.safetensors` orthonormality (`B.8..35`) | `max \|B^T B - I_3\| = 3.534e-07`, `s = 1.15` (all 56 FP32 tensors finite) |
| Equivalence `W' x` vs `y - ((y @ B) * s) @ B^T` (blocks 8, 17, 25, 35) | `max_abs_err = 3.815e-05` to `4.578e-05` (FP32) |
| Triton fused kernel — mixer (`extra_update=None`, mixed mask) | Stock rows bit-identical; projected rows `fp32_max_err = 4.768e-07` |
| Triton fused kernel — MoE (`extra_update!=None`, mixed mask) | Stock rows bit-identical; projected rows `fp32_max_err = 4.768e-07` |
| `torch.compile` meta-tensor `fake_impl` trace | Passed |
| OpenAI protocol `ablate` → `extra_args` & `cache_salt` logic | Passed |

### Throughput & MTP Overhead (~5.9k cold prefill, 3 rounds each)

| Sampling | Route | Median Prefill | Median Decode | MTP Acceptance | Time / Step |
|---|---|---|---|---|---|
| `temp=1.0, top_p=1.0, min_p=0.005` (400 tok) | Stock (`ablate: false`) | 16,006 tok/s | 199.7 tok/s | 40.90% (539/1,318) | — |
| `temp=1.0, top_p=1.0, min_p=0.005` (400 tok) | Projected (`ablate: true`) | 16,046 tok/s (+0.25%) | 192.0 tok/s (-3.90%)* | 37.70% (515/1,366) | — |
| Greedy `temp=0.0` (500 tok, step timing) | Stock (`ablate: false`) | 15,209 tok/s | 203.8 tok/s | 42.75% (690/1,614) | 9.10 ms |
| Greedy `temp=0.0` (500 tok, step timing) | Projected (`ablate: true`) | 15,682 tok/s (+3.12%) | 213.3 tok/s (+4.65%) | 48.36% (737/1,524) | 9.22 ms (**+1.34% / +0.12 ms**) |

*\*Under `temp=1.0` sampling, round-level decode ranged 178.7–206.0 tok/s due to MTP acceptance variance. Greedy per-step timing isolates raw fused-kernel overhead at `+0.12 ms/step` (`+1.34%`).*

### Hybrid Prefix-Cache Isolation (`block_size=768`, `mamba_block_size=768`, 2,836-token prompt)

Measured via Prometheus counter `vllm:prefix_cache_hits_total` delta per request:

| Step | Route | Latency | Cache Hit Tokens | Expected |
|---|---|---|---|---|
| 1 | Stock (cold) | 0.351 s | 0 | 0 |
| 2 | Stock (warm) | 0.240 s | 2,304 | >= 2,000 |
| 3 | Projected (cold after stock) | 0.318 s | **0** | 0 (no cross-contamination) |
| 4 | Projected (warm) | 0.209 s | 2,304 | >= 2,000 |
| 5 | Stock (still warm) | 0.177 s | 2,304 | >= 2,000 |

### Runtime & Feature Compatibility

- **Zero-reload hot-swap:** Alternating stock and projected requests keeps the exact same container ID and PID (0 s switch).
- **Mixed concurrent batching:** 6 simultaneous parallel requests (3 stock, 3 projected) completed with HTTP 200, zero CUDA/vLLM errors, and clean per-request separation.
- **Capabilities on projected route:** `reasoning_effort` (`low` / `high`) with reasoning split, OpenAI tool calling, and multimodal PNG vision inputs all passed.
- **Memory & CUDA graphs:** Graph capture completed in 23 s (`3.08 GiB`), total KV cache capacity `2,125,654` tokens (`85.5 GiB` used at `gpu_memory_utilization=0.90`), zero graph breaks or recompilations, clean VRAM release on unload.

## Credits

- Base Blackwell `b12x` + MXFP8 + MTP recipe: [`willyb23/NemoChonk-Nano-95B-RTX-PRO-6000-vLLM`](https://huggingface.co/willyb23/NemoChonk-Nano-95B-RTX-PRO-6000-vLLM)
- Low-rank `abliteration_edit.safetensors` delta format and weights: [OpenUncensored](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored)
- Base model: [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
- Inference engine: [`vllm-project/vllm`](https://github.com/vllm-project/vllm)

## License

Licensed under the [Apache License 2.0](LICENSE), matching vLLM and the base recipe. The base model weights and edit delta remain subject to their upstream licenses (Mistral 5 Ecosystem Open-Weight License).
