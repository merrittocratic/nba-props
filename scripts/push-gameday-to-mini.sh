#!/bin/bash
# ============================================================================
# push-gameday-to-mini.sh - seed the Mac Mini with the game-day forecast's files
# ============================================================================
# One way only, laptop -> Mini, and one time: the files the game-day forecast
# (nbaprops.gamedaylive) reads and nothing on the Mini makes. After this the
# Mini's own 05:00 job keeps the reports current (prepare --refresh-reports).
#
# It never overwrites or deletes a file on the Mini (rsync --ignore-existing,
# no --delete), so a second run only adds what is missing and cannot put an
# older copy over something the Mini's jobs have updated since. Without --go it
# only lists what would be copied.
#
# What goes over (about 1.2 GB the first time):
#   data/gameday/                 the 2019-2025 pieces, walk files, kept lists and
#                                 dictionary (catalog Part R); not smoke/, logs/,
#                                 absent_compare/ or reports_view/raw_view/ (links
#                                 to laptop paths; the Mini makes its own)
#   data/gameday/reports_view/    the six parsed report tables
#   data/injury_reports_nba*/     the NBA report PDFs and their index.csv files
#   data/tidy_long/               only the frozen tip-off kept lists and
#                                 tuned_settings.json, if the Mini lacks them
#
# Uses plain SSH as merrittocracyclaw, as scripts/pull-from-mini.sh does.
#
# Usage, on the laptop from anywhere:
#   scripts/push-gameday-to-mini.sh        # list what would be copied
#   scripts/push-gameday-to-mini.sh --go   # copy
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
for need in data/gameday/features_eve.parquet data/gameday/work \
            data/gameday/reports_view/injhist_matched.parquet \
            data/injury_reports_nba_new data/tidy_long/tuned_settings.json; do
  if [ ! -e "$need" ]; then
    echo "[push] missing on the laptop: $need" >&2
    exit 1
  fi
done

echo "[push] $MODE: $REPO/data -> $HOST:$REMOTE_DIR/data (nothing on the Mini is overwritten)"

# -R keeps each path as given from data/ down, so one call covers all the pieces.
if ! rsync "${FLAGS[@]}" -R \
    --exclude='data/gameday/smoke/' \
    --exclude='data/gameday/logs/' \
    --exclude='data/gameday/absent_compare/' \
    --exclude='data/gameday/reports_view/raw_view/' \
    data/gameday \
    data/injury_reports_nba \
    data/injury_reports_nba_six \
    data/injury_reports_nba_eve \
    data/injury_reports_nba_new \
    data/tidy_long/tuned_settings.json \
    data/tidy_long/kept_features_minutes.txt \
    data/tidy_long/kept_features_rate_pts.txt \
    data/tidy_long/kept_features_rate_reb.txt \
    data/tidy_long/kept_features_rate_ast.txt \
    data/tidy_long/kept_features_rate_fg3m.txt \
    "$HOST:$REMOTE_DIR/"; then
  echo "[push] rsync failed: check NBA_PROPS_MINI (user@host) and NBA_PROPS_MINI_DIR" >&2
  exit 1
fi

if [ "$MODE" = "list" ]; then
  echo "[push] listed only; run with --go to copy"
else
  echo "[push] done"
fi
