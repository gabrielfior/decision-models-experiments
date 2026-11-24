#!/usr/bin/env bash
# Re-run the Phase 2 variant comparison with full-length states (Phase 2 was scored with states cut at 1024 tokens).
# Identical recipe to Phase 2 (train9k9,open, 30k-row sample, seed 0), adapters saved so they can be re-scored later.
set -u
cd "$(dirname "$0")/.."
S=${SCRATCH:?}
COMMON="--rows train9k9,open --max-rows 30000 --epochs 1 --rank 64 --seed 0 --save-adapter --dev-n 1000"
launch() {  # name, args
  ( uvx modal run inkling/modal_app.py::job --script inkling/train.py --name "$1" --gpu B200 --args "$2" > "$S/$1.log" 2>&1; echo FIN >> "$S/$1.log" ) &
  sleep 5
}
launch r-a0      "--variant a_readout $COMMON"
launch r-b-qb    "--variant b_prefix_bidir --b-question-bidir $COMMON"
launch r-c-post3 "--variant c_midlayer --post-keep 3 $COMMON"
launch r-c-post0 "--variant c_midlayer --post-keep 0 $COMMON"
launch r-d-p2    "--variant d_loops --loop-passes 2 $COMMON"
launch r-e-pure  "--variant e_pointer $COMMON"
wait
