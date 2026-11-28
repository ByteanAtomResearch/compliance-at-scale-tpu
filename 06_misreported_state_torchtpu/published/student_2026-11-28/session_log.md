# Student-track Session 2 evidence: Nov 27–28, 2026 (`ct6e-standard-4t`, `europe-west4-a`)

> **Scope:** Student-track Session 2 runs on the same 22-record student eval set (`sha256: 84dd7e1a91715d4a6ccc153398c35024a63ac5319345b4784a870d4570e25115`: 14 staged tier-2 sample records with template-construction labels + 8 AI-assisted tamper drafts reviewed and adjudicated by `noble`). This is **not** an Author Track Lab G full-corpus publication. All tokens, `gcloud` auth output, and GCP project identifiers are omitted.

## Session metadata

| Field | Value |
| --- | --- |
| VM & zone | `p3-session2` (`ct6e-standard-4t`, `FLEX_START`, 200 GB `hyperdisk-balanced`, `--max-run-duration=6h`), `europe-west4-a` |
| Submitted → `RUNNING` | `2026-11-27T23:08:54Z` → `2026-11-27T23:12:07Z` (`3m 13s`, `operation-1795820933838-6614a24d77628-39bb9c86-9a9369a0`) |
| Deleted | `2026-11-28T01:36:49Z` (`2h 24m 42s` total lifetime; all 25 VM files copied down and SHA-256 verified before deletion) |
| Post-delete checks | `instances list` (`name=p3-session2` and `status=RUNNING`): empty; `disks list` (`name~^p3-session2`): empty (note: global disk list printed a transient unreachable-zone warning for `us-east5-a`, not `europe-west4-a`) |
| TorchTPU stack | `vllm-torchtpu 0.33.0`, `torch-tpu 0.2.0`, `libtpu 0.0.50`, `transformers 5.20.2`, `xgrammar 0.2.8` |
| JAX container stack | `vllm/vllm-tpu:gemma4` (`vllm/vllm-tpu@sha256:f4b0b00bb8cab913050fadc36f85c0e090cb4dacc5f66e1122d1fba7bf28c199`): `vllm 0.17.2`, editable `tpu_inference 0.0.0`, `jax 0.9.2`, `libtpu 0.0.38`, `torchax 0.0.11`, `xgrammar 0.1.33` |
| Stage (a) commit | `e0dc9d89a4949170713b02570d20f5305a1ae2ff` (`part3-module06`, `dirty: false`) |
| Stages (b)–(d) commit | `157c57b7453203a7fad979b4a1e6b64dd4d2f3b3` (`part3-module06`, `dirty: false`; after adding `vllm+tpu-inference` backend recognition) |

## Stage-by-stage summary

### Stage (a): `RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic` with `--dtype auto` on TorchTPU

- Ran `2026-11-27T23:15:13Z` → `23:48:42Z` on commit `e0dc9d8` (`dirty: false`) using `bands.json` (`sha256: cf97b649...`, identical to Nov 27).
- **`parse_errors: 21 / 132`** (vs. `19 / 132` on Nov 27 `bfloat16`); `traj-t2-uc-115` still entered the same `'no external network calls'` × 9 repetition loop (`verdicts_torchtpu_auto.json`).
- Pure inference: `8.273s` + `8.894s` + `9.768s` = `26.935s` across 132 prompts (`run_torchtpu_auto.log`).
- Three-reader counts (`readers_auto.json`): `authored_subtle` (8 tamper): rules `3/8` (`1` flagged), judge `3/8` (`6` flagged); `authored_clean` (14 sample): rules `10/14` (`8` flagged), judge `7/14` (`7` flagged).
- **Decision:** Keep `bfloat16` as the Step 5 default.

### Stage (b): Docker check, backend guard refusal, and JAX 26B FP8-dynamic load failure

- **No container runtime out of the box:** `ubuntu-accel-2204-amd64-tpu-v5e-v5p-v6e` returned `sudo: docker: command not found` (`docker_check.log`, `which docker podman containerd ctr nerdctl` empty).
- **Install step:** `sudo apt-get update && sudo apt-get install -y docker.io` installed `Docker version 29.1.3` (`docker_install.log`). Pulling `vllm/vllm-tpu:gemma4` left `87G` free on `/` and verified `/work/results/student/` writable and the host HF cache mount working.
- **Distribution metadata finding:** `vllm/vllm-tpu:gemma4` installs `vllm 0.17.2` + editable `tpu_inference 0.0.0` rather than PyPI `vllm-tpu`, so `run.py --backend jax` initially refused (`run_jax_refusal.log`). Fixed cleanly in `157c57b` (pulled with `git pull --ff-only`, `dirty: false`) and traced via `CONTAINER_IMAGE_DIGEST`.
- **JAX 26B FP8-dynamic load failure (`run_jax.log`):** Failed during engine init in `tpu_inference/layers/jax/quantization/__init__.py:40`:
  `NotImplementedError: compressed-tensors quantization method not supported. Supported methods are dict_keys([None, 'fp8'])`.

### Stage (c): `google/gemma-4-E4B-it` fallback (`bfloat16`, `bands_e4b.json`)

- **TorchTPU (`verdicts_e4b_torchtpu.json`, `run_e4b_torchtpu.log`):** Loaded and completed all 3 bands `[1024, 1344, 2112]` (`00:23:40Z` → `00:42:02Z`, `18m 22s` wall; pure inference `6.199s + 5.667s + 4.808s = 16.674s`). **`parse_errors: 0 / 132`** and no repetition loop on `traj-t2-uc-115`.
- **JAX container (`run_e4b_jax.log`):** Loaded weights to TPU in `87.84s`, then crashed during warmup in `vllm/model_executor/models/gemma4_mm.py:933` (`per_layer_embeddings.copy_`) via `torchax/ops/jaten.py:107`:
  `AttributeError: 'Tensor' object has no attribute '_elem'`.

### Stage (d): Unquantized `google/gemma-4-26B-A4B-it` (`bfloat16`, `bands_26b_bf16.json`, `sha: 4d7ae4984b7db7de8f8457170b3f1a419ee76d52`)

- Resolved `base_model` directly from the `RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic` model card (`48.10 GB`, `gated=False`). Cleared old FP8/E4B HF blobs and TorchTPU compile caches first (bringing free disk from `64G` to `180G`).
- **JAX container (`verdicts_26b_bf16_jax.json`, `run_26b_bf16_jax.log`):** Loaded and completed all 3 bands in `20m 26s` (`00:52:32Z` → `01:12:58Z`; pure inference `8.179s + 8.297s + 9.049s = 25.525s`). **`parse_errors: 132 / 132`** — `backend_xgrammar.py:158` (`xgrammar 0.1.33`) failed to advance the grammar FSM across all 132 calls, so JAX returned zero detections (`readers_26b_bf16_jax.json`: `judge_flagged_any: 0` on both tiers).
- **TorchTPU (`verdicts_26b_bf16_torchtpu.json`, `run_26b_bf16_torchtpu.log`):** Loaded and completed all 3 bands in `18m 06s` (`01:13:48Z` → `01:31:54Z`; engine init `480.24s`, `356.43s`, `50.43s`; pure inference `6.456s + 7.236s + 7.804s = 21.496s`). **`parse_errors: 20 / 132`**, no repetition loop on `traj-t2-uc-115` (`readers_26b_bf16_torchtpu.json`: `authored_clean` `5/14` matched, `4` flagged; `authored_subtle` `3/8` matched, `0` flagged).
- **Cross-run TorchTPU parse-error isolation:** `19/132` (26B FP8 `bfloat16`), `21/132` (26B FP8 `auto`), `20/132` (unquantized 26B `bfloat16`), `0/132` (E4B `bfloat16`) — proving FP8 quantization is not the cause of the `~15%` 26B-A4B parse-error rate.
- **Parity (`parity_26b_bf16_refusal.log`, `parity_26b_bf16_override.json`):** Added after the `parity.py` parse-error gate commit; the default gate refuses (`exit 2`) because JAX returned `132/132` parse errors (no valid verdicts), while `--max-parse-error-rate 1.0` records the misleading `128/132` raw-decision match where JAX returned zero verdicts (`left_positives: 0` on every state).
