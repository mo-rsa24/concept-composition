#!/bin/bash
# RunPod batch two: the three reads of a twice-per-step evaluation run, on the cluster's CPU after the pod's pictures are copied
# back and checked (overlap stats, contact, count read), beside the twice-per-step candidate and the lower-on-top paste, as every
# count-queue item is read.   bash batch2_read.sh <run>     (pictures in <run>-twice/rows, reads in <run>-twice/read)
set -euo pipefail
R=${1:?run}
HERE=$(cd "$(dirname "$0")" && pwd)
PY=/home-mscluster/mmolefe/miniforge3/envs/co3/bin/python
P=/datasets/mmolefe/poe_repair_min/paper1
LONE="--red-dir $P/paper1-first-lone-red --blue-dir $P/paper1-first-lone-blue --mean-empty $P/paper1-first-lone-red/mean-empty.pt"
F="--split $P/paper1-first-lone-red/split.json --set evaluation --side touching --counts 1,2,3"
ROWS=$P/$R-twice/rows,$P/paper1-methodA-joint4-w192-u48k-twice/rows,$P/paper1-first-row-paste-lower
export CUDA_VISIBLE_DEVICES=
$PY $HERE/paper1_overlap_stats.py --run $R-twice/read --pictures "$ROWS" $LONE $F
$PY $HERE/paper1_sample.py contact --run $R-twice/read --folders "$ROWS" --mean-empty $P/paper1-first-lone-red/mean-empty.pt $F
$PY $HERE/paper1_count_read.py read --run $R-twice/read --folders "$ROWS" --mean-empty $P/paper1-first-lone-red/mean-empty.pt $F
$PY - "$P/$R-twice/read/count-read.json" <<'PY'
import json, sys
for k, v in json.load(open(sys.argv[1])).items():
    print(k.split("/")[-2] if k.endswith("rows") else k.split("/")[-1], v["pooled"])
PY
