# 🧭 Runbook: launching and harvesting a run on the cluster

Navigation: 📋 [Index](../00-INDEX.md)

Contents: [1. Decide where a run goes](#1-decide-where-a-run-goes) ·
[2. Launch on a shared device](#2-launch-on-a-shared-device) ·
[3. Harvest what is running](#3-harvest-what-is-running) ·
[4. Watch a Paper 1 or Paper 2 training in W&B](#4-watch-a-paper-1-or-paper-2-training-in-wb) ·
[5. Logging a run to W&B](#5-logging-a-run-to-wb)

The full reasoning behind each step, the mandatory safety rules for the shared-device path, and
the disk-guard and `co3`-path checks a job must pass before it starts are in the
[launch protocol](../../environment/hpc/execution-protocol.md). This theme holds only the commands;
that file holds the why.

## Table of contents

- [1. Decide where a run goes](#1-decide-where-a-run-goes)
- [2. Launch on a shared device](#2-launch-on-a-shared-device)
- [3. Harvest what is running](#3-harvest-what-is-running)
- [4. Watch a Paper 1 or Paper 2 training in W&B](#4-watch-a-paper-1-or-paper-2-training-in-wb)
- [5. Logging a run to W&B](#5-logging-a-run-to-wb)
- [🖼️ In pictures, code and further reading](#in-pictures-code-and-further-reading)
- [Cross-references](#cross-references)

## 1. Decide where a run goes

Navigation: 📋 [TOC](#table-of-contents) | [Next](#2-launch-on-a-shared-device) ➡️

`unverified`, written 2026-11-22 from `environment/hpc/execution-protocol.md`, not run this
sitting

GPU work goes through `sbatch`, inside the administrator's caps of one `biggpu` job and six
`bigbatch` jobs per user. In order, stop at the first match.

⚠️ The `sbatch` line starts a real job on the cluster, so check the partition and time limit in its header first.

```bash
scripts/cluster.sh sh "squeue -u mmolefe"   # your own interactive job on biggpu? run inside it
scripts/cluster.sh sh "sinfo -p biggpu"     # idle biggpu node and your one biggpu job slot free? use biggpu, else bigbatch
scripts/cluster.sh run "sbatch scripts/<job>.sbatch"   # commit first; its header names the partition
```

✅ Expected: `squeue` lists your own jobs, `sinfo` shows node states, and `sbatch` prints
`Submitted batch job <id>`.

❌ **`sbatch` is denied**: an administrator cap was reached. Wait and submit again. An SSH launch
instead needs the owner's yes, filed with `python3 scripts/progress_board.py ask`.

## 2. Launch on a shared device

Navigation: ⬅️ [Previous](#1-decide-where-a-run-goes) | 📋 [TOC](#table-of-contents) | [Next](#3-harvest-what-is-running) ➡️

`unverified`, transcribed 2026-08-24, not run this sitting

⚠️ Needs the owner's yes through `python3 scripts/progress_board.py ask` before it runs, and so do
the `nohup` commands recorded in other recipes. It starts a real process outside Slurm on a node
another user may be sharing. Read the safety rules in
`execution-protocol.md` first (never start on a device carrying a foreign process, re-check the
device inside the launch script itself, keep VRAM within the free device only, record node/device/PID
in the log header). A free device reads roughly 0MiB used and 0% utilisation.

```bash
ssh <node> nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
ssh <node> 'GPU=<free index> nohup bash /abs/path/to/launch.sh > /abs/path/to/logs/<name>.log 2>&1 &'
sleep 5; ssh <node> 'pgrep -af "train"; tail -20 /abs/path/to/logs/<name>.log'
```

**Every path must be absolute.** A non-interactive SSH command starts in `$HOME`, not the repo,
and `cd <repo> &&` is not reliable (`known-failures.md`, entry `poe-launch-001`, three identical
silent failures on 2026-08-19). The launch script does `cd "$REPO"` internally so the caller
needs no working directory.

✅ Expected: the `pgrep` line shows the new process; the log tail shows the block of checks that
runs before anything else passing (disk guard, `co3` path check, `nvidia-smi` guard) followed by
real training/generation output.

❌ **`pgrep` shows nothing**: the launch failed before backgrounding; read the full log, not just
the tail, for the guard that aborted it before the run started.

## 3. Harvest what is running

Navigation: ⬅️ [Previous](#2-launch-on-a-shared-device) | 📋 [TOC](#table-of-contents) | [Next](#4-watch-a-paper-1-or-paper-2-training-in-wb) ➡️

`unverified`, transcribed 2026-08-24, not run this sitting

Two execution modes, and Slurm only sees one of them:

```bash
scripts/cluster.sh sh "squeue -u mmolefe"   # normal sbatch jobs
scripts/cluster.sh sh "ssh <node> \"pgrep -af 'sweep|train'\""   # runs launched with nohup; invisible to squeue
```

**Why both.** New runs go through `sbatch`, and Slurm sees them. A run already started with `nohup`
outside Slurm, or one the owner approved that way, is invisible to it, so a harvest that only
checks `squeue` will report "nothing running" while a real run is still going on another node.

✅ Expected: the output count against what the plan expected, and the tail of the log, per
`CLAUDE.md`'s "Harvest reads three execution modes, not one."

No ❌ branch beyond an unreachable node, which is an SSH/network problem, not a harvest problem.

## 4. Watch a Paper 1 or Paper 2 training in W&B

Navigation: ⬅️ [Previous](#3-harvest-what-is-running) | 📋 [TOC](#table-of-contents) | [Next](#5-logging-a-run-to-wb) ➡️

Every training started through `paper1_gpu.sbatch`, `paper1_train.sbatch`, `toy/ladder_gpu.sbatch` or `paper2_launch.sh` logs to
W&B project `prime_lab/poe-repair-animals-compose` and evaluates itself while it trains, because those scripts export
`TRAIN_MONITOR=1`. Called directly, the scripts keep every option below off. `TRAIN_MONITOR=0` on the launch line turns it off.

| Script | Option | What it does |
|---|---|---|
| `paper1_interaction.py train` | `--eval-every N` (launch default 1000), `--eval-seeds 48` | every N updates samples 48 fixed tuning touching seeds (16 per count) with the correction applied twice per step, and logs `eval/contact`, `eval/counts_right`, `eval/both_right`, `eval/mostly_purple`, a grid and a per-picture table with a note. |
| | `--eval-reference <ckpt>`, `--eval-split <split.json>` | the candidate (`paper1-methodA-joint4-w192-u48k`) is read once on the same seeds, cached in `monitor-reference/` and drawn as `reference/*`; `none` skips it. |
| `loss_ladder.py ladder`, `stack.py step`, `harder_toy.py curve` / `all` | `--wandb`, `--eval-every N` (launch default 250), `--eval-seeds 64` | one W&B run per training (loss, held-out loss), and every N updates the clean touching share, contact and purple on the first 64 tuning seeds, with a grid. |
| `paper2_identity_dial.py train` | `--eval-every N` (launch default 250), `--eval-pairs-file`, `--eval-seeds` | every N steps the 8 look-alike test pairs at seed 13001 are drawn with the current dial beside CO3's cached row, and the sheet, `eval/pixel_change_median` and a table with an empty note column are logged. |
| | `--eval-budget 0.1` | 8 pictures cost about 60 training steps on a 3090, so after the first evaluation any one that would take evaluation past a tenth of the projected training time is skipped; a 1,000-step run keeps its step-250 sheet. `0` draws every one. |

✅ Expected: on the run's W&B page, the `eval` section gains a point and a new grid at each interval, and `<run>/monitor/` holds the
same grids and a `monitor.jsonl` locally. A training run produces the same weights with the evaluation on or off.

❌ If the log shows no `eval` line after the first interval, look in it for `wandb: not logging` (the credentials) and for a
missing `split.json` or pairs file, which stops the run at its start.

## 5. Logging a run to W&B

Navigation: ⬅️ [Previous](#4-watch-a-paper-1-or-paper-2-training-in-wb) | 📋 [TOC](#table-of-contents) | [Next](#in-pictures-code-and-further-reading) ➡️

Every new Paper 1 run gets a plain title, notes and a group in W&B, and pictures: a training gets the in-training monitor
([section 4](#4-watch-a-paper-1-or-paper-2-training-in-wb)), and a sampling run gets the read logger below as the last step of its
chain. The title is plain English with colons or parentheses as separators; the notes say in 2 or 3 sentences what the run changes
from the best version, why, and the bar it is judged against, with every number's meaning. The folder's code name is kept as the
tag `code:<run>`. Groups: `count fixes`, `scaling curve`, `expert count ceiling`.

**A training** (`paper1_interaction.py train`; every flag defaults to the old behaviour):

```bash
paper1_interaction.py train --run <run> ... --eval-every 1000 \
    --wandb-title "Count guidance: two-count correction with counts hidden on 12 percent of examples" \
    --wandb-notes "<what it changes, why, the bar>" --wandb-tags "P1-w,two-count,paper1" --wandb-group "count fixes"
```

**A sampling run**, one more step in a `paper1_gpu.sbatch` chain after `paper1_count_read.py read` (CPU only; it also runs on the
login node, and a W&B failure exits 0 so it never fails the chain):

```bash
+ paper1_wandb_read.py --run <run>/<part>-wandb --read /datasets/mmolefe/poe_repair_min/paper1/<run>/<part>-read/count-read.json \
    --reference /datasets/mmolefe/poe_repair_min/paper1/paper1-p1u-schedule-uniform/read/count-read.json \
    --title "<plain title>" --notes "<what it changes, why, the bar>" --tags "<item>,screen,paper1" --group "count fixes"
```

`--reference` is the read it is judged against: Method A twice per step on the 384 tuning touching cases (the line above) for a
screen, `paper1-methodA-joint4-w192-u48k-twice/read/count-read.json` for the 626 test cases. When a read file holds several picture
folders, `--pictures <folder>` and `--reference-pictures <folder>` pick one; the default is the first, the run's own.

✅ Expected: a run of job type `paper1-read` in the project with summary numbers (`read/counts_right`, `read/contact`,
`read/both_right`, `read/mostly_purple`, each as a count of cases and as a share, and per asked count), the table `read/summary`,
the annotated grid `read/grid` (frame green when both counts are right, red when wrong), the per-picture table `read/pictures`, and
with a reference `vs_reference/counts_right_repaired` and `_broken` (cases the reference got wrong and this run right, and the
reverse). Locally, `<run>/<part>-wandb/wandb-read.json` holds the same numbers and the W&B link, beside `grid.png`.

❌ If `wandb-read.json` holds `wandb_error`, the numbers are still right; rerun the same line on the login node once W&B answers.

**A training without a monitor** gets a progress check every 2 hours from the pulse, which logs each round as its own W&B run
("Progress check: self-attention at <checkpoint time> UTC"); start it from the login node:

```bash
PULSE_PARTITION=batch nohup setsid bash 2-classifier-guidance/scripts/paper1/paper1_pulse.sh <run> [<run> ...] \
    >> /datasets/mmolefe/poe_repair_min/paper1/pulse/pulse-loop.log 2>&1 < /dev/null &
```

✅ Expected: `pulse-loop.log` gains a `round paper1-pulse-<time> job <id>` line every 2 hours and stops by itself when no listed
run is still in the queue.

<!-- related:start (drain) -->
<a id="in-pictures-code-and-further-reading"></a>

## 🖼️ In pictures, code and further reading

Navigation: ⬅️ [Previous](#5-logging-a-run-to-wb) | 📋 [TOC](#table-of-contents) | [Next](#cross-references) ➡️

A launch on this cluster is an `sbatch` submission and a two-mode harvest, with an SSH route that needs the owner's yes. The pictures below are a flowchart of that order and the guard block one real launcher runs before it starts anything.

### How it fits together

```mermaid
flowchart TD
  A["1. squeue: do I hold an interactive job?"]:::guard -->|"no"| B["sinfo: is a biggpu node idle and my slot free?"]:::guard
  B -->|"yes"| F["sbatch on biggpu"]:::load
  B -->|"no"| H["sbatch on bigbatch"]:::load
  F -->|"denied: wait, submit again"| B
  H -->|"denied: wait, submit again"| B
  B -.->|"only with the owner's yes"| C["2. nvidia-smi: is a shared device free?"]:::guard
  C -->|"free"| D["ssh node, nohup bash launch.sh"]:::work
  F --> E["3. harvest: squeue and pgrep"]:::judge
  H --> E
  D --> E
  E --> G["output count and log tail"]:::out
classDef guard fill:#fff3cd,stroke:#999;
classDef load fill:#dbeafe,stroke:#999;
classDef work fill:#e8e8f5,stroke:#999;
classDef judge fill:#ede1fb,stroke:#999;
classDef out fill:#dcfce7,stroke:#999;
```

*Key: yellow is a check before anything starts, blue a queue, grey a process you started, purple the read of what is running, green what you keep.* Read it top to bottom: the first two yellow boxes and the blue boxes are section 1, the third yellow box and the grey box are section 2, the purple and green boxes are section 3. Section 1 stops at the first match, so a held interactive job is used directly. The chart draws the path where that answer is no, and the dashed edge opens only with the owner's yes.

### The code behind it

The guard block of `1-lora-correction/scripts/mechanism_study/run_corrector_curve.sh` (lines 37 to 45) is what "re-check the device inside the launch script itself" means in section 2:

```bash
USED_MIB=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU" | tr -dc '0-9')
if [ "${USED_MIB:-9999}" -gt 1024 ]; then
  echo "guard: device $GPU has ${USED_MIB}MiB in use (>1GiB), refusing to start on a foreign process" >&2
  exit 4
fi
UTIL=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader -i "$GPU")
case "$UTIL" in *N/A*|*reset*) echo "guard: device $GPU reports utilization '$UTIL' (faulted, poe-launch-002), refusing" >&2; exit 6 ;; esac
export CUDA_VISIBLE_DEVICES="$GPU"
"$PY" -c 'import torch, sys; sys.exit(0 if torch.cuda.is_available() else 7)' || { echo "guard: torch.cuda.is_available() is False on device $GPU, refusing (poe-launch-002)" >&2; exit 7; }
```

- Line 37 reads memory in use in MiB; line 38 refuses above 1024, which is the "foreign process" rule.
- Lines 42 and 43 refuse a faulted card, whose utilisation reads `[N/A]` or contains `reset`; this is `poe-launch-002`.
- Line 45 refuses a card that lists in `nvidia-smi` but cannot run torch, the third way a device can look free and not be.

**Two scripts, two thresholds.** `scripts/launch_sdlora.sh` accepts a device with under 100 MiB in use, or under 4096 MiB in use at 0% utilisation, because one device carries an idle 2.9 GB residency from another user (its own comment). `run_corrector_curve.sh` refuses anything above 1024 MiB. The page's section 1 describes a free device as roughly 0 MiB used; the two scripts differ from each other and from that description, and this block changes none of them.

### What comes out

No recorded output of these three commands is on this page, and each section is marked `unverified`. Two recipes that did run on a shared device record what came back: the corrector recipe's [step 5](running-the-langevin-corrector.md#5-render-the-eight-seed-sheets-the-adapter-tail-and-the-clean-tail) lists its output files and row counts, and the probing recipe's [step 3](probing-a-pooled-lora-checkpoint.md#3-resume-a-pooled-training-from-a-checkpoint-on-a-free-device---ran-2026-09-01) quotes a real log.

### Go deeper

| What | Link |
|---|---|
| Launch protocol, with the reasons and the safety rules | [execution protocol](../../environment/hpc/execution-protocol.md) |
| Which node has which card and which python | [the cluster nodes](../../environment/hpc/nodes.md) |
| How long a step, a save and an eval take | [throughput](../../environment/hpc/throughput.md) |
| The relative-path launch failure | [poe-launch-001](../../environment/known-failures.md#entry-id-poe-launch-001) |
| A recipe that uses the guards on a seven-stage launcher | [running the Langevin corrector](running-the-langevin-corrector.md) |
| A recipe that resumes and trains on a free device | [probing a pooled LoRA checkpoint](probing-a-pooled-lora-checkpoint.md) |
| Reading the log a launch writes | [reading a training run](../looking-at-what-a-run-produced/reading-a-training-run.md) |

### Still open

- No screenshot or pasted output of `squeue`, `sinfo` or the `nvidia-smi` query exists for this page; all three sections are `unverified`.
- No picture shows a launch. The only path under an `artifacts/` folder with "launch" in its name is a walk folder in `1-lora-correction/artifacts/drips/answering-the-reviewers/`, and it holds two markdown files.
<!-- related:end -->

## Cross-references

Navigation: ⬅️ [Previous](#in-pictures-code-and-further-reading) | 📋 [TOC](#table-of-contents)

- The mention of **SSH launch**, whose relative paths resolve in `$HOME` and kill the run before `nohup` starts, in [the failure catalog entry poe-launch-001](../../environment/known-failures.md#entry-id-poe-launch-001).
- The mention of **one-job-per-user rule** in [the PRZE-10 compute plan](../../1-lora-correction/report/paper-review/prze-10-compute.md), whose third outcome starts long jobs with `nohup` and checks them with `pgrep`, a route that needs the owner's yes.
- The mention of **launch on a shared device** in [the environment index, under Before I...](../../environment/00-INDEX.md#before-i).

<!-- built-to: PAGE_LOOK_FORMAT v1 -->
