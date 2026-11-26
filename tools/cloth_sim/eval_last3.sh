#!/bin/bash
# Evaluate the last three epoch checkpoints of a run (the checkpoints the judgement is made on):
#   bash tools/cloth_sim/eval_last3.sh <run dir> [<out dir>]
# The three newest <run dir>/checkpoints/epoch_NNNN.pth (by NNNN) go to eval/eval_cloth_size.py with <run dir>/hparams.json; the default out dir is
# <run dir>/eval_epochNNNN_last3 (NNNN of the newest), so a second call after more training does not meet an existing folder. The device comes from CUDA_VISIBLE_DEVICES
# (the caller's); env EVAL_DEVICE (default cuda), EVAL_EXTRA (more options, e.g. "--max_eps 2 --batch_size 2") and PY (the python to use, default `python`) can be changed.
# CLOTH_SIM_CACHE (the frame cache, see datasets/cloth_sim_ds.py) and TORCH_HOME are used when they are set. Fewer than three checkpoints is an error.
set -e
RUN=${1:?usage: eval_last3.sh <run dir> [<out dir>]}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." >/dev/null && pwd)
PY=${PY:-python}
if [ -n "${TORCH_HOME:-}" ]; then export TORCH_HOME; fi
RUN=$(cd "$RUN" >/dev/null && pwd)
CK=$(ls "$RUN"/checkpoints/epoch_[0-9][0-9][0-9][0-9].pth 2>/dev/null | sort | tail -n 3)
N=$(echo "$CK" | grep -c . || true)
if [ "$N" -lt 3 ]; then echo "eval_last3: $RUN has $N epoch checkpoints, three are needed" >&2; exit 2; fi
LAST=$(echo "$CK" | tail -n 1 | sed -E 's/.*epoch_([0-9]{4})\.pth/\1/')
OUT=${2:-$RUN/eval_epoch${LAST}_last3}
case "$OUT" in /*) ;; *) OUT="$PWD/$OUT" ;; esac
cd "$REPO"
echo "eval_last3: $(echo $CK | tr '\n' ' ') -> $OUT"
exec $PY eval/eval_cloth_size.py --config "$RUN/hparams.json" --checkpoints $CK --out_dir "$OUT" --device "${EVAL_DEVICE:-cuda}" ${EVAL_EXTRA:-}
