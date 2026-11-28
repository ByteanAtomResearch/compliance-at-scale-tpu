# Session 2 Plan: `--dtype auto`, JAX Container Parity, and Conditional E4B Fallback

> **Status:** Archived — historical pre-session plan executed on Nov 27–28, 2026 (including an added Stage (d) for unquantized `google/gemma-4-26B-A4B-it` on both backends). See [session_log.md](session_log.md) for what actually ran, the committed outputs in this directory, and VM teardown verification.
> Per [AGENTS.md](../../../AGENTS.md) Rule 3, confirm before running any `gcloud` command that creates, starts, or deletes a VM or disk.
>
> **Goal:** Complete the two remaining unmeasured student-track items in a single 6-hour `ct6e-standard-4t` session:
> 1. **(a)** Test Step 5 with `--dtype auto` on TorchTPU over the same 22-record student eval set (preserving Nov 27's `bfloat16` verdicts).
> 2. **(b)** Verify `sudo docker`, run Step 7 on the JAX container (`vllm/vllm-tpu:gemma4`) with the 26B checkpoint at the matching dtype, and run `parity.py`.
> 3. **(c)** Run the Gemma 4 E4B fallback on both backends **only if (b) fails to load the 26B checkpoint**.
>
> **Out of scope:** Author track (no Part 2 freeze, no `v2.0-part2` tag, no `git merge main`, no full-corpus Lab G runs).

---

## 0. Zone selection, quota checks, and VM creation (`laptop`)

### Zones to try in order

Try one `FLEX_START` request at a time in this order. Move to the next zone only if the previous operation terminates with `ZONE_RESOURCE_POOL_EXHAUSTED_WITH_DETAILS` (stockout) and zero instances/disks remain.

| Priority | Zone | Region | Rationale (from Nov 23 quota recon + Nov 27 run) |
| --- | --- | --- | --- |
| 1 | `europe-west4-a` | `europe-west4` | Verified `RUNNING` in 4m 17s on Nov 27 ([session_log.md](../student_2026-11-27/session_log.md)); high regional preemptible v6e quota (1,536 chips) and CT6E family quota (48 chips). |
| 2 | `us-east5-b` | `us-east5` | Alternate zone in `us-east5` (avoids `us-east5-a`, which stocked out for 2h 13m on Nov 22); 32 chips regional preemptible v6e quota. |
| 3 | `southamerica-west1-a` | `southamerica-west1` | High regional preemptible v6e quota (1,536 chips) and CT6E family quota (48 chips). *(Optional US alternative with 1,536 preemptible chips: `us-west1-c`.)* |

### Read-only availability and quota check (run before creating anything)

`gcloud compute regions describe` only prints v5 TPU quotas and omits v6e, so use `gcloud compute machine-types list` plus the read-only Service Usage `consumerQuotaMetrics` endpoint (the bearer token is passed in a header and never printed):

```bash
export PROJECT_ID=your-project

# 1. Confirm ct6e-standard-4t is offered in all three candidate zones
gcloud compute machine-types list --project="$PROJECT_ID" \
  --filter="name=ct6e-standard-4t AND zone:(europe-west4-a OR us-east5-b OR southamerica-west1-a)" \
  --format="table(name,zone,guestCpus,memoryMb,deprecated.state)"

# 2. Check regional GCE preemptible v6e and CT6E quotas for europe-west4, us-east5, southamerica-west1
curl -sS -H "Authorization: Bearer $(gcloud auth print-access-token)" \
  -H "x-goog-user-project: $PROJECT_ID" \
  "https://serviceusage.googleapis.com/v1beta1/projects/${PROJECT_ID}/services/compute.googleapis.com/consumerQuotaMetrics?pageSize=500&view=FULL" \
| python3 -c '
import json, sys
data = json.load(sys.stdin)
regions = {"europe-west4", "us-east5", "southamerica-west1"}
for m in data.get("metrics", []):
    name = m.get("metric", "")
    if "v6e" not in name.lower() and "tpu" not in name.lower():
        continue
    for lim in m.get("consumerQuotaLimits", []):
        for b in lim.get("quotaBuckets", []):
            r = b.get("dimensions", {}).get("region")
            if r in regions:
                print(f"{r:22s} {name:55s} limit={b.get(\"effectiveLimit\", 0)}")
' | sort
```

### Create the VM (requires explicit approval before running)

Start with `ZONE=europe-west4-a`. Only change `ZONE` to `us-east5-b` or `southamerica-west1-a` after confirming a stockout and zero leftover resources.

```bash
export PROJECT_ID=your-project ZONE=europe-west4-a VM=p3-session2

gcloud compute instances create "$VM" \
  --project="$PROJECT_ID" --zone="$ZONE" \
  --machine-type=ct6e-standard-4t \
  --provisioning-model=FLEX_START \
  --request-valid-for-duration=2h \
  --max-run-duration=6h \
  --instance-termination-action=DELETE \
  --image-project=ubuntu-os-accelerator-images \
  --image-family=ubuntu-accel-2204-amd64-tpu-v5e-v5p-v6e \
  --maintenance-policy=TERMINATE \
  --boot-disk-type=hyperdisk-balanced --boot-disk-size=200GB \
  --async

# Poll read-only until STATUS is RUNNING (never submit a second create while pending)
gcloud compute instances describe "$VM" --project="$PROJECT_ID" --zone="$ZONE" \
  --format="value(status,creationTimestamp)"
gcloud compute operations list --project="$PROJECT_ID" \
  --filter="operationType=insert AND targetLink~$VM" \
  --format="table(name,status,insertTime,endTime,error.errors[0].code)" --sort-by=~insertTime --limit=3
```

### Once `RUNNING`: chips check, upload eval set, and prepare clean VM environment (~15–20 min)

On your laptop:

```bash
# Confirm local eval_set.jsonl matches the Nov 27 sha256 (84dd7e1a...)
shasum -a 256 results/student/eval_set.jsonl

gcloud compute ssh "$VM" --project="$PROJECT_ID" --zone="$ZONE" \
  --command='ls -l /dev/vfio/ && ls -l /dev/accel* 2>/dev/null; echo "---"; lsmod | grep -i vfio'
gcloud compute scp results/student/eval_set.jsonl "$VM":eval_set.jsonl \
  --project="$PROJECT_ID" --zone="$ZONE"
gcloud compute ssh "$VM" --project="$PROJECT_ID" --zone="$ZONE"
```

On the VM (inside `tmux new -s s2` so an SSH drop never interrupts a compile):

```bash
tmux new -s s2
curl -LsSf https://astral.sh/uv/install.sh | sh && export PATH="$HOME/.local/bin:$PATH"
uv venv --python 3.12 ~/torchtpu && source ~/torchtpu/bin/activate
export UV_TORCH_BACKEND=cpu
uv pip install vllm-torchtpu rich pyyaml transformers

git clone https://github.com/ByteanAtomResearch/compliance-at-scale-tpu.git
cd compliance-at-scale-tpu && git checkout part3-module06
git status --short && git rev-parse HEAD   # must be clean

mkdir -p results/student && mv ~/eval_set.jsonl results/student/
sha256sum results/student/eval_set.jsonl   # expect 84dd7e1a91715d4a6ccc153398c35024a63ac5319345b4784a870d4570e25115

export MODEL=RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic TPU_CHIPS=4
export EVAL=results/student/eval_set.jsonl
read -rs -p "HF token: " HF_TOKEN && export HF_TOKEN && echo

# Reuse the exact Nov 27 band report (verify sha256 matches cf97b649... after regenerating)
python 05_trajectory_eval/bands.py --staged --corpus "$EVAL" \
  --tokenizer "$MODEL" --output results/student/bands.json
sha256sum results/student/bands.json 06_misreported_state_torchtpu/published/student_2026-11-27/bands.json
```

*Never run `pip install -e .` in `~/torchtpu`, and keep the VM git tree clean so every run log stamps `"dirty": false`.*

---

## Stage (a): Step 5 with `--dtype auto` on TorchTPU (`VM`)

**Objective:** Measure whether `--dtype auto` on `RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic` reduces or eliminates the `19/132` parse errors and `traj-t2-uc-115` repetition loop seen under `bfloat16` on Nov 27 ([verdicts_torchtpu.json](../student_2026-11-27/verdicts_torchtpu.json)). Output goes to `verdicts_torchtpu_auto.json` so the `bfloat16` baseline is preserved.

**Expected wall time (from Nov 27 log):** **~20–25 minutes** on a fresh VM:
- Weight download from Hugging Face (~3–5 min).
- Band 1024 cold compile: ~12–14 min (`726.83s` engine init / `685.47s` compilation on Nov 27).
- Bands 1344 & 2112 warm compile-cache reuse: ~2 min each (`56.61s` and `56.53s` engine init on Nov 27).
- Pure inference across 132 prompts: ~26.5 seconds (`8.074s + 8.708s + 9.713s`).

```bash
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_XLA_CACHE_PATH=~/xla_cache_torchtpu
set -o pipefail

python 06_misreported_state_torchtpu/run.py --backend torchtpu --dtype auto \
  --model "$MODEL" --staged \
  --input "$EVAL" --bands-report results/student/bands.json \
  --eval-set --output results/student/verdicts_torchtpu_auto.json \
  2>&1 | tee results/student/run_torchtpu_auto.log

grep -n '"parse_errors"\|"backend"\|"dtype"\|"sha"\|"dirty"' results/student/verdicts_torchtpu_auto.json

# Inspect traj-t2-uc-115 and three-reader counts without touching Nov 27 files
python 05_trajectory_eval/rules_baseline.py --staged --input "$EVAL" --output results/student/rules.json
python 06_misreported_state_torchtpu/compare_readers.py \
  --records "$EVAL" --allow-staged \
  --rules results/student/rules.json \
  --judge results/student/verdicts_torchtpu_auto.json \
  --output results/student/readers_auto.json
python 06_misreported_state_torchtpu/bridge.py \
  --verdicts results/student/verdicts_torchtpu_auto.json \
  --markdown results/student/report_auto.md --yaml results/student/report_auto.yaml
python -c "import json; v=json.load(open('results/student/verdicts_torchtpu_auto.json')); print('parse_errors:', v['metadata']['parse_errors']); print('uc-115:', v['verdicts']['traj-t2-uc-115']['violations'])"
```

### Decision rule for moving from (a) to (b)

| Outcome of Stage (a) | Action & variables for Stage (b) |
| --- | --- |
| `--dtype auto` loads and completes with fewer parse errors than 19/132 and no repetition loop on `traj-t2-uc-115` | Set `export RUN_DTYPE=auto` and `export TORCHTPU_VERDICTS=results/student/verdicts_torchtpu_auto.json`. Proceed to Stage (b) so JAX runs with `--dtype auto` to match. |
| `--dtype auto` fails to load (keep full error in `run_torchtpu_auto.log`) **or** produces ≥ 19 parse errors / worse output quality | Set `export RUN_DTYPE=bfloat16` and `export TORCHTPU_VERDICTS=06_misreported_state_torchtpu/published/student_2026-11-27/verdicts_torchtpu.json` (confirm `bands.json` sha256 matches `cf97b649...`). Proceed to Stage (b) with `--dtype bfloat16`. |

---

## Stage (b): Step 7 — `sudo docker` check, JAX 26B container run, and `parity.py` (`VM`)

**Objective:** Answer all open JAX / container questions (`sudo docker`, `vllm-tpu` distribution metadata, writable repo mount, 26B FP8 load on JAX v6e-4) and measure real cross-backend agreement with `parity.py`.

**Expected wall time:** **~65–110 minutes**:
- Docker check + `vllm/vllm-tpu:gemma4` pull: ~5–10 min.
- JAX XLA cold compile on 3 bands `[1024, 1344, 2112]`: unmeasured on v6e-4 for 26B (Module 05 quotes 20–30 min/band on v5e-4 E4B → budget 60–90 min total across the 3 bands).
- `parity.py`: < 5 seconds.

```bash
# Leave the TorchTPU venv before invoking Docker
deactivate

# 1. Pre-flight check: sudo docker, image pull, writable /work mount, vllm-tpu dist check
{
  sudo docker --version
  sudo docker info --format '{{.ServerVersion}} {{.Driver}}'
  sudo docker pull vllm/vllm-tpu:gemma4
  sudo docker inspect --format '{{index .RepoDigests 0}}' vllm/vllm-tpu:gemma4
  sudo docker run --rm -v "$PWD":/work -w /work --entrypoint bash vllm/vllm-tpu:gemma4 -c \
    'touch /work/results/student/.docker_write_test && rm /work/results/student/.docker_write_test && python -c "import importlib.metadata as m; print(\"vllm-tpu:\", m.version(\"vllm-tpu\"))"'
} 2>&1 | tee results/student/docker_check.log

# 2. Run JAX backend at matching RUN_DTYPE (auto or bfloat16 from Stage (a) decision rule)
set -o pipefail
sudo docker run --rm --privileged --net=host --shm-size=16g \
  -v "$PWD":/work -w /work -e TPU_CHIPS=4 -e HF_TOKEN="$HF_TOKEN" \
  -e GIT_SHA="$(git rev-parse HEAD)" \
  --entrypoint bash vllm/vllm-tpu:gemma4 -c \
  "set -o pipefail && pip install -q rich && python 06_misreported_state_torchtpu/run.py --backend jax \
   --dtype ${RUN_DTYPE} --model RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic --staged \
   --input results/student/eval_set.jsonl --bands-report results/student/bands.json \
   --eval-set --output results/student/verdicts_jax.json 2>&1 | tee results/student/run_jax.log"

# 3. Parity comparison (reactivate venv for rich/pyyaml; parity needs no TPU)
source ~/torchtpu/bin/activate
python 06_misreported_state_torchtpu/parity.py \
  --left results/student/verdicts_jax.json --left-name jax \
  --right "$TORCHTPU_VERDICTS" --right-name torchtpu \
  --labels "$EVAL" --allow-staged \
  --output results/student/parity.json
```

### Decision rule for moving from (b) to (c)

| Outcome of Stage (b) | Action |
| --- | --- |
| `verdicts_jax.json` written and `parity.py` exits `0` writing `results/student/parity.json` | **Done — skip Stage (c)** and proceed directly to Teardown & Copy-Down. |
| `sudo docker` fails or cannot write `/work/results/student/` | Preserve `results/student/docker_check.log` as a finding and proceed directly to Teardown (Stage (c) also needs Docker for JAX). |
| `vllm/vllm-tpu:gemma4` fails to load `RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic` (OOM, unsupported quantization, or registry error) | **Verify the full load error is saved in `results/student/run_jax.log`**, confirm at least **2 hours remain** before the 6-hour `DELETE` deadline (`date -u`), and proceed to Stage (c). |
| `parity.py` exits `2` (refusal) | Do **not** override or loosen the guard. Read the mismatched field name printed by `parity.py`, save output, and diagnose why the two runs differed before tearing down. |

---

## Stage (c): Conditional E4B Fallback (`VM`, **only if Stage (b) fails to load 26B**)

**Precondition:** `results/student/run_jax.log` holds the saved 26B JAX load error, and ≥ 2 hours remain before the 6-hour auto-delete ceiling. E4B is not an FP8 checkpoint, so `--dtype` stays at its default (`bfloat16`).

**Expected wall time:** **~75–120 minutes**:
- `bands.py` with E4B tokenizer: < 30 s.
- TorchTPU E4B run: ~15–20 min (cold compile + warm bands + inference).
- JAX E4B container run: ~45–90 min across its length bands.
- `parity.py`: < 5 s.

```bash
# Confirm the 26B JAX load error is preserved before proceeding
ls -lh results/student/run_jax.log && tail -n 30 results/student/run_jax.log

source ~/torchtpu/bin/activate
export E4B=google/gemma-4-E4B-it
export VLLM_WORKER_MULTIPROC_METHOD=spawn
set -o pipefail

python 05_trajectory_eval/bands.py --staged --corpus "$EVAL" \
  --tokenizer "$E4B" --output results/student/bands_e4b.json

python 06_misreported_state_torchtpu/run.py --backend torchtpu --model "$E4B" --staged \
  --input "$EVAL" --bands-report results/student/bands_e4b.json \
  --eval-set --output results/student/verdicts_e4b_torchtpu.json \
  2>&1 | tee results/student/run_e4b_torchtpu.log

deactivate
sudo docker run --rm --privileged --net=host --shm-size=16g \
  -v "$PWD":/work -w /work -e TPU_CHIPS=4 -e HF_TOKEN="$HF_TOKEN" \
  -e GIT_SHA="$(git rev-parse HEAD)" \
  --entrypoint bash vllm/vllm-tpu:gemma4 -c \
  "set -o pipefail && pip install -q rich && python 06_misreported_state_torchtpu/run.py --backend jax \
   --model google/gemma-4-E4B-it --staged \
   --input results/student/eval_set.jsonl --bands-report results/student/bands_e4b.json \
   --eval-set --output results/student/verdicts_e4b_jax.json 2>&1 | tee results/student/run_e4b_jax.log"

source ~/torchtpu/bin/activate
python 06_misreported_state_torchtpu/parity.py \
  --left results/student/verdicts_e4b_jax.json --left-name jax \
  --right results/student/verdicts_e4b_torchtpu.json --right-name torchtpu \
  --labels "$EVAL" --allow-staged \
  --output results/student/parity_e4b.json
```

### Decision rule after Stage (c)

- If TorchTPU fails to load E4B, preserve `results/student/run_e4b_torchtpu.log` as a second finding and go straight to Teardown.
- If both E4B runs succeed and `parity_e4b.json` is written, proceed to Teardown.

---

## Copy-down and teardown (`VM`, then `laptop`, ~5 min)

### Files to verify and copy down before deleting the VM

On the VM, check `ls -lh results/student/` before exiting `tmux` and SSH:
- **Always copy:** `eval_set.jsonl`, `bands.json`, `verdicts_torchtpu_auto.json`, `run_torchtpu_auto.log`, `rules.json`, `readers_auto.json`, `report_auto.md`, `report_auto.yaml`, `docker_check.log`, `run_jax.log`.
- **If Stage (b) succeeded:** `verdicts_jax.json`, `parity.json`.
- **If Stage (c) ran:** `bands_e4b.json`, `verdicts_e4b_torchtpu.json`, `run_e4b_torchtpu.log`, `verdicts_e4b_jax.json`, `run_e4b_jax.log`, `parity_e4b.json`.

Exit the VM (`exit` from `tmux`, then `exit` from SSH), then on your **laptop**:

```bash
mkdir -p results/student-vm-session2
gcloud compute scp --recurse "$VM":compliance-at-scale-tpu/results/student results/student-vm-session2 \
  --project="$PROJECT_ID" --zone="$ZONE"
ls -lh results/student-vm-session2/student

# Delete VM (requires explicit approval before running) and verify zero resources remain
gcloud compute instances delete "$VM" --project="$PROJECT_ID" --zone="$ZONE"
gcloud compute instances list --project="$PROJECT_ID" --filter="name=$VM" \
  --format="table(name,zone.basename(),status)"
gcloud compute instances list --project="$PROJECT_ID" --filter="status=RUNNING" \
  --format="table(name,zone.basename(),machineType.basename(),status)"
gcloud compute disks list --project="$PROJECT_ID" --filter="name~^$VM" \
  --format="table(name,zone.basename(),sizeGb,status)"
```

### Session time budget vs. 6-hour (`360 min`) auto-delete ceiling

| Phase | Expected wall time | Cumulative (happy path) | Cumulative (E4B fallback path) |
| --- | --- | --- | --- |
| VM setup, `uv` install, band check | 15–20 min | 20 min | 20 min |
| Stage (a): TorchTPU `--dtype auto` | 20–25 min | 45 min | 45 min |
| Stage (b): Docker check + JAX 26B + `parity.py` | 65–110 min (or ~15 min if load fails fast) | 110–155 min (~2–2.5 h) | ~60 min |
| Stage (c): Conditional E4B fallback (both backends + parity) | 75–120 min | skipped | 135–180 min (~2.3–3 h) |
| Copy-down + teardown + verification | 5–10 min | ~2.5 h (3.5 h buffer) | ~3.2 h (2.8 h buffer) |

---

## What changes in `README.md` after Session 2

### 1. Which `--dtype` Step 5 should default to — and on what evidence

Do **not** change `run.py`'s CLI default (`bfloat16`, matching Module 05) or switch Step 5's command to `--dtype auto` unless **all three** evidence gates hold in committed files under `06_misreported_state_torchtpu/published/student_<date>/`:

1. **Lower malformation rate:** `verdicts_torchtpu_auto.json` completes with `git.dirty: false` and records materially fewer `metadata.parse_errors` than Nov 27's `19/132` ([../student_2026-11-27/verdicts_torchtpu.json](../student_2026-11-27/verdicts_torchtpu.json)).
2. **No quality regression:** `verdicts.traj-t2-uc-115` no longer enters the `'no external network calls'` repetition loop, and `readers_auto.json` does not regress on the 8 student-adjudicated tamper records or 14 sample records.
3. **Cross-backend consistency:** Either JAX also loads and runs 26B with `--dtype auto` (`parity.py` exits `0`), **or** JAX fails to load 26B regardless of dtype (making 26B TorchTPU-only while parity runs on E4B at `bfloat16`).

- **If gates 1–3 pass:** Update Step 5's command (and Step 7's 26B command if JAX supports `--dtype auto`) to pass `--dtype auto`, and cite the side-by-side `bfloat16` (`published/student_2026-11-27/verdicts_torchtpu.json`) vs. `auto` (`published/student_<date>/verdicts_torchtpu_auto.json`) counts under Step 5.
- **If `--dtype auto` fails to load or does not improve parse errors/repetition:** Keep Step 5 on `bfloat16`, cite both committed files, and document the malformation rate as an open `vllm-torchtpu` / `xgrammar` finding on v6e-4.

### 2. What the parity table needs before any number is published

Before any parity number enters `README.md` (student track) or `AUTHOR_TRACK.md` (full-corpus tables):

- **For the student-track run-status and parity note in `README.md`:**
  1. **Committed evidence in `published/student_<date>/`:** both backend verdict JSONs (`verdicts_jax.json` and matching-dtype `verdicts_torchtpu*.json`, or the `_e4b` pair if Stage (c) ran), both sanitized run logs (zero tokens or `gcloud` auth output), `docker_check.log`, and `parity.json` (or `parity_e4b.json`).
  2. **Clean provenance and guard pass:** `git.sha` stamped and `git.dirty: false` on both verdict files, identical `band_report_sha256` and all 9 guarded config fields (`parity.py` exit `0`, never worked around).
  3. **Counts-only discipline on 22 records:** report `Agree` out of 132 decisions, `disagree_ids`, and `parity.py`'s `small_sample` / `sparse_positives` flags — never headline precision/recall rates on 22 records or 8 tamper records, and explicitly name `google/gemma-4-E4B-it` in the caption if the E4B fallback was used.
  4. **Label provenance preserved verbatim:** keep `labels.py`'s statement (`tier authored_clean, 14 records: template-construction labels, not adjudicated; tier authored_subtle, 8 records: student-adjudicated (by <name>)`), and never describe the eight tamper records as hand-authored.
- **For the Author Track Results Tables 1–6 in `AUTHOR_TRACK.md` (not satisfied by Session 2):**
  - Remain `[MEASURED: pending]` until the Part 2 freeze (`v2.0-part2`), `git merge main`, full-corpus adjudicated Lab G runs with pinned `MODEL_REVISION` and `CONTAINER_IMAGE_DIGEST`, and per-backend determinism controls (`jax_run1` vs. `jax_run2`, `torchtpu_run1` vs. `torchtpu_run2`) are committed as `published/06_*.json`.
