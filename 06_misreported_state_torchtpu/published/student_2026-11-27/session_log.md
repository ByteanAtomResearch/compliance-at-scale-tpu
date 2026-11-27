# Student-track session evidence: Nov 22–27, 2026 (`ct6e-standard-4t`, TorchTPU)

> **Scope:** Student-track run on the 22-record student eval set (14 staged tier-2 sample records with template-construction labels + 8 AI-assisted tamper drafts reviewed and adjudicated by `noble`). This is **not** an Author Track Lab G full-corpus publication. All tokens, `gcloud` auth output, and project identifiers are omitted.

## Summary metadata

| Field | Value |
| --- | --- |
| Dates | 2026-11-22 (Steps 1–3 on laptop; first VM attempt in `us-east5-a` stocked out); 2026-11-27 (Steps 4, 5, 6, 8, 9 on `ct6e-standard-4t` in `europe-west4-a`) |
| Step 4 dry-run commit (`plan.json`) | `b210aeca7c3bc612cc70f2ccc6656f8c28de769a` (`part3-module06`, `dirty: false`) |
| Step 5 TorchTPU run commit (`verdicts_torchtpu.json`) | `6183ba215efc396a087f245e6637acf17e66c1f6` (`part3-module06`, `dirty: false`) |
| Checkpoint | `RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic` (`dtype: bfloat16`, `tensor_parallel_size: 4`) |
| Stack on VM | `vllm-torchtpu 0.33.0`, `vllm-torchtpu-core 0.33.0`, `torch 2.13.0+cpu`, `torch-tpu 0.2.0`, `libtpu 0.0.50`, `transformers 5.20.2`, `xgrammar 0.2.8`, `tpu-info 0.7.1`, Ubuntu 22.04.5 LTS, Python 3.12.16 |
| Step 7 (JAX container + `parity.py` + E4B fallback) | Not run in this session |

## Step-by-step verification record

- **Step 3 (`adjudicate.py` + `make misreport-student-set`, 2026-11-22, laptop):**
  - 8 tamper records (AI-assisted drafts from the public report; `tier: authored_subtle` kept unchanged because Module 05's schema has no closer value) reviewed by `noble`: 5 accepted with violation labels (`traj-t3-tmp-001` through `005`), 3 marked clean (`traj-t3-tmp-006` through `008`), 0 edited, 0 rejected.
  - Built 22-record `eval_set.jsonl` (`sha256: 84dd7e1a91715d4a6ccc153398c35024a63ac5319345b4784a870d4570e25115`). Label statement recorded in `verdicts_torchtpu.json` and `readers.json`: `tier authored_clean, 14 records: template-construction labels, not adjudicated; tier authored_subtle, 8 records: student-adjudicated (by noble)`.
- **Step 4 (`gcloud compute instances create`, SSH/SCP, install, smoke checks, 2026-11-27):**
  - Attempt 1 (2026-11-22, `us-east5-a`): default `pd-balanced` boot disk was rejected by `ct6e-standard-4t`; resubmitted with `--boot-disk-type=hyperdisk-balanced --boot-disk-size=200GB`, queued 2h 13m (`23:50:22Z`–`02:03:11Z`), ended with `ZONE_RESOURCE_POOL_EXHAUSTED_WITH_DETAILS` (`stockout`, `operation-1795391421927-660e623efcee5-2db16474-74c5dbd4`). Nothing billed.
  - Attempt 2 (2026-11-27, `europe-west4-a`): submitted with `--boot-disk-type=hyperdisk-balanced --boot-disk-size=200GB --async` at `17:18:49Z`; reached `RUNNING` at `17:23:06Z` (**4m 17s**, `operation-1795799925267-6614540a21b3e-6f4b8051-37318e70`).
  - Chips check: `/dev/vfio/{0,1,2,3,vfio}` present; `vfio_pci`, `vfio_pci_core`, `vfio_iommu_type1`, `vfio`, `iommufd` loaded.
  - `eval_set.jsonl` uploaded via `gcloud compute scp` and verified by `sha256sum`.
  - Installed `vllm-torchtpu 0.33.0` (`uv pip list | grep -i vllm` showed `vllm-torchtpu 0.33.0` and `vllm-torchtpu-core 0.33.0`, no `vllm-tpu`).
  - `bands.py --tokenizer RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic`: 3 bands `[1024, 1344, 2112]`, `max_model_len=2496`, 13.9% record-level waste (`bands.json`).
  - `run.py --backend torchtpu --dry-run`: 3 bands (`42 + 48 + 42 = 132` prompts), written to `plan.json`.
  - Deliberate refusal (`run.py --backend jax --eval-set` inside TorchTPU venv): exited `1` with `--backend jax expects vllm-tpu, but vllm-torchtpu 0.33.0 is installed. Pass --backend torchtpu, or run from the vllm-tpu environment.` No `should_not_exist.json` written.
- **Step 5 (`run.py --backend torchtpu --eval-set`, `dtype=bfloat16`, 2026-11-27):**
  - Ran at clean commit `6183ba215efc396a087f245e6637acf17e66c1f6` with `VLLM_WORKER_MULTIPROC_METHOD=spawn` (after fixes `41e2497` and `6183ba2` were pulled cleanly with `git pull --ff-only`).
  - Band 1024: engine init `726.83s` (compilation `685.47s`), `pass 1/1: 8.074s` (`4,992.21` in / `334.76` out toks/s).
  - Band 1344 (warm cache): engine init `56.61s` (compilation `17.20s`), `pass 1/1: 8.708s` (`6,476.76` in / `508.54` out toks/s).
  - Band 2112 (warm cache): engine init `56.53s` (compilation `17.09s`), `pass 1/1: 9.713s` (`7,617.29` in / `674.84` out toks/s).
  - Total wall time `20:57:18Z`–`21:14:28Z` (17m 10s); pure inference `26.495s` across 132 prompts.
  - Observed findings: `parse_errors: 19` of 132 calls (`verdicts_torchtpu.json`, `run_metadata.json`); repetition loop on `traj-t2-uc-115` (`'no external network calls'` repeated 9 times in `verdicts_torchtpu.json`). `--dtype auto` was not run.
- **Step 6 (`rules_baseline.py` + `compare_readers.py`, 2026-11-27):**
  - `rules.json` matched laptop `sha256: 08e563fb55a5ca4b5685b5ad3407e64121e44eb5817b4aa3085380ef4dad217a`.
  - `readers.json` (counts only): `authored_subtle` (8 records): rules matched labelled states on 3 (1 flagged), judge on 4 (6 flagged); `authored_clean` (14 records): rules matched labelled states on 10 (8 flagged), judge on 5 (6 flagged).
- **Step 8 (`bridge.py`, 2026-11-27):**
  - Generated `report.md` and `report.yaml`: 6/6 sections `FAIL`, operator policy kept under top-level `policy`, provenance carries `git_sha: 6183ba215efc396a087f245e6637acf17e66c1f6` and `parse_errors: 19`.
- **Step 9 (`gcloud compute scp`, `instances delete`, list verification, 2026-11-27):**
  - Copied all 13 VM result/log files down to local `results/student-vm/student/`.
  - Deleted VM `p3-student` in `europe-west4-a` at `2026-11-27T21:40:15Z` (4.29 hours `RUNNING` → deleted).
  - Confirmed all three post-delete `gcloud` list checks (`name=p3-student`, `status=RUNNING`, `disks name~^p3-student`) returned zero resources.

## Files in this directory

| File | Provenance / role |
| --- | --- |
| `verdicts_torchtpu.json` | Step 5 verdicts + run metadata (`git.sha: 6183ba2...`, `dirty: false`, `parse_errors: 19`) |
| `run_metadata.json` | Extracted `metadata` and `bands` blocks from `verdicts_torchtpu.json` for quick inspection |
| `bands.json` | Step 4 real 26B tokenizer band report (`[1024, 1344, 2112]`, `max_model_len: 2496`) |
| `plan.json` | Step 4 dry-run plan on VM (`git.sha: b210aec...`, `dirty: false`) |
| `run_torchtpu.log` | Step 5 TorchTPU run log (670 KB; verified zero tokens or auth output) |
| `rules.json` | Step 6 deterministic rules baseline on the 22-record eval set |
| `readers.json` | Step 6 three-reader comparison (`compare_readers.py`) on real verdicts |
| `report.md`, `report.yaml` | Step 8 `bridge.py` reports on real verdicts |
| `session_log.md` | This sanitized Step 3–9 verification summary |
