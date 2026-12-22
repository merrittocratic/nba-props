#!/bin/bash
# ============================================================================
# push-ingameshadow-to-mini.sh - seed the Mac Mini with the in-game shadow run's model files
# ============================================================================
# One way only, laptop -> Mini, and one time: the slim model files nbaprops.ingameshadow reads
# and nothing on the Mini makes (plan_ingame_live.md, step 6). WRITTEN, NOT RUN: Steve decides
# when (plan step 4: ask first). Nothing else is needed from the laptop: the pre-game inputs come
# from the Mini's own daily forecast (data/site_build, archive/ included), the snapshots from its
# own livegame capture, and the code from git.
#
# It never overwrites or deletes a file on the Mini (rsync --ignore-existing, no --delete). The
# model files are fixed (fitted through 2023-24, used as fitted); if they ever change, move the
# old folder aside on the Mini first, so the job's models_version column says which was used.
# Without --go it only lists what would be copied.
#
# What goes over (about 49 MB): data/ingame_shadow_models/
#   trees.pkl, trees_refit.pkl, steptrees.pkl   the checkpoint trees, the between-checkpoint refit
#                                               and the step trees (models and range tables only)
#   possnet/gru_s42, gru_s43, gru_s44/          model.pt, norm.npz, log.json of the three GRUs
#
# Uses plain SSH as merrittocracyclaw, as scripts/pull-from-mini.sh does.
#
# Usage, on the laptop from anywhere:
#   scripts/push-ingameshadow-to-mini.sh        # list what would be copied
#   scripts/push-ingameshadow-to-mini.sh --go   # copy
#
# Override with env vars if needed:
#   NBA_PROPS_MINI       user@host of the Mini
#                        (default: merrittocracyclaw@Stephens-mac-mini.local)
#   NBA_PROPS_MINI_DIR   repo path on the Mini,
#                        relative to that user's home (default: nba-props)
# ============================================================================

set -euo pipefail

HOST="${NBA_PROPS_MINI:-merrittocracyclaw@Stephens-mac-mini.local}"
REMOTE_DIR="${NBA_PROPS_MINI_DIR:-nba-props}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"

case "${1:-}" in
  "") MODE="list" ;;
  --go) MODE="copy" ;;
  *) echo "usage: $0 [--go]" >&2; exit 2 ;;
esac

FLAGS=(-az --ignore-existing --stats --exclude=.DS_Store --exclude='*.tmp')
if [ "$MODE" = "list" ]; then
  FLAGS+=(-n -v)
fi

cd "$REPO"
for need in data/ingame_shadow_models/trees.pkl data/ingame_shadow_models/trees_refit.pkl \
            data/ingame_shadow_models/steptrees.pkl \
            data/ingame_shadow_models/possnet/gru_s42/model.pt \
            data/ingame_shadow_models/possnet/gru_s43/model.pt \
            data/ingame_shadow_models/possnet/gru_s44/model.pt; do
  if [ ! -e "$need" ]; then
    echo "[push] missing on the laptop: $need (make it with ingameforecast.save_slim)" >&2
    exit 1
  fi
done

echo "[push] $MODE: $REPO/data/ingame_shadow_models -> $HOST:$REMOTE_DIR/data (nothing on the Mini is overwritten)"

# -R keeps each path as given from data/ down.
if ! rsync "${FLAGS[@]}" -R data/ingame_shadow_models "$HOST:$REMOTE_DIR/"; then
  echo "[push] rsync failed: check NBA_PROPS_MINI (user@host) and NBA_PROPS_MINI_DIR" >&2
  exit 1
fi

if [ "$MODE" = "list" ]; then
  echo "[push] listed only; run with --go to copy"
else
  echo "[push] done"
fi
