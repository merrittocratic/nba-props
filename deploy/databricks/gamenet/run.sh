#!/usr/bin/env bash
# Runs on the Databricks GPU node: reads the workload parameters, then fit and/or sample.
# No secrets: the volume is reached with the run's own workspace identity.
set -euo pipefail
cd "$CODE_SOURCE_PATH"
export PYTHONPATH="$CODE_SOURCE_PATH/src${PYTHONPATH:+:$PYTHONPATH}"
export CUBLAS_WORKSPACE_CONFIG=":4096:8"
param() {
  python -c "import os, yaml; v = yaml.safe_load(open(os.environ['HYPERPARAMETERS_PATH'])).get('$1', ''); print('' if v is None else v)"
}
STAGE=$(param stage); FOLD=$(param fold); SEED=$(param seed); WORK=$(param work_dir)
BATCH=$(param batch); EPOCHS=$(param epochs); MAXMIN=$(param max_minutes)
MAXG=$(param max_games); SIMS=$(param sims); STARTS=$(param starts); CHUNK=$(param chunk_games)
TAG=""
EXTRA=()
if [ -n "$MAXG" ] && [ "$MAXG" != "0" ]; then
  # a smoke run: its fit and draws go to fit_s<seed>_smoke<N>/ and samples_s<seed>_smoke<N>/,
  # so it cannot overwrite a real run's files
  EXTRA=(--max-games "$MAXG"); TAG="_smoke$MAXG"
fi
nvidia-smi || true
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
ls -la "$WORK/$FOLD"
for n in games.parquet steps.npz roster_appeared.parquet roster_earlier.parquet rows.parquet meta.json; do
  [ -f "$WORK/$FOLD/$n" ] || { echo "missing $WORK/$FOLD/$n: upload the fold folder first (README.md)"; exit 1; }
done
[ -f "$WORK/$FOLD/roster_strict.parquet" ] || echo "no roster_strict.parquet: the strict pre-game run will be skipped"
# The module writes every checkpoint, model and draw file on the node's local disk first and
# then copies it to the volume in one pass (volume paths take no random writes or appends).
if [[ "$STAGE" == *fit* ]]; then
  python -m nbaprops.gamenet fit --fold "$FOLD" --seed "$SEED" --device cuda --work-dir "$WORK" \
    --batch "$BATCH" --epochs "$EPOCHS" --max-minutes "$MAXMIN" ${EXTRA[@]+"${EXTRA[@]}"}
fi
if [[ "$STAGE" == *sample* ]]; then
  SAMPLE_EXTRA=()
  if [ -n "$TAG" ]; then SAMPLE_EXTRA=(--max-games 40 --model-tag "$TAG"); fi
  python -m nbaprops.gamenet sample --fold "$FOLD" --seed "$SEED" --device cuda --work-dir "$WORK" \
    --sims "$SIMS" --starts "$STARTS" --chunk-games "$CHUNK" ${SAMPLE_EXTRA[@]+"${SAMPLE_EXTRA[@]}"}
fi
