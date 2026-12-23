#!/bin/bash
# ============================================================================
# pull-from-mini.sh - copy the Mac Mini's captured data to the laptop
# ============================================================================
# One way only, Mini -> laptop, into data/mini/ (gitignored). It mirrors the
# Mini's data/ folder: raw/, manifest.csv, logs/. Never deletes anything on
# either side and never writes to the Mini. The laptop's own data/ (dev runs,
# probes) is left untouched. Only new or changed files are copied, so rerunning
# is cheap; run it whenever you want fresh data.
#
# The manifest's `path` column holds the Mini's absolute paths. On the laptop,
# map them by keeping everything from "raw/" on, under data/mini/.
#
# --light copies only what a storyline data packet reads (the skill in
# .claude/skills/storyline-data-packet): data/tidy_long without
# features_wide.parquet (games, box scores, plays, stints, injuries) and
# data/site_build (our forecast and the books' lines), plus data/health (the Mini's daily
# health check; the folder may not exist there yet, which is not an error). About 0.6 GB the first
# time, then only the files the night changed: seconds. The raw snapshots, the
# game-day files and the features table are left for the full pull.
#
# Uses plain SSH as merrittocracyclaw, the account Earnest runs under: you'll
# be asked for that account's Mini password unless a key is set up. If the key
# file ~/.ssh/nba_props_pull exists (or NBA_PROPS_MINI_KEY names one) it is
# used, so no password is asked (README, "Morning pull on the laptop").
# --batch never asks for anything: with no working key it fails at once. The
# laptop's launchd job (deploy/launchd/com.merritt.nba-props.pull.plist) runs
# --light --batch each morning.
#
# Usage, on the laptop from anywhere:
#   scripts/pull-from-mini.sh            # copy everything
#   scripts/pull-from-mini.sh --light    # copy what a data packet reads
#   scripts/pull-from-mini.sh --dry-run  # list what would be copied
#   (options combine: --light --dry-run, --light --batch)
#
# Override with env vars if needed:
#   NBA_PROPS_MINI       user@host of the Mini
#                        (default: merrittocracyclaw@Stephens-mac-mini.local)
#   NBA_PROPS_MINI_DIR   repo path on the Mini,
#                        relative to that user's home (default: nba-props)
#   NBA_PROPS_MINI_KEY   SSH private key file (default: ~/.ssh/nba_props_pull
#                        when it exists, else SSH's own defaults)
# ============================================================================

set -euo pipefail

HOST="${NBA_PROPS_MINI:-merrittocracyclaw@Stephens-mac-mini.local}"
REMOTE_DIR="${NBA_PROPS_MINI_DIR:-nba-props}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$REPO/data/mini/"

KEY="${NBA_PROPS_MINI_KEY:-$HOME/.ssh/nba_props_pull}"

LIGHT=0
BATCH=0
FLAGS=(-az --partial --stats --exclude=.DS_Store)
for arg in "$@"; do
  case "$arg" in
    --dry-run) FLAGS+=(-n -v) ;;
    --light) LIGHT=1 ;;
    --batch) BATCH=1 ;;
    *) echo "usage: $0 [--light] [--dry-run] [--batch]" >&2; exit 2 ;;
  esac
done

SSH=(ssh)
if [ -f "$KEY" ]; then
  SSH+=(-i "$KEY" -o IdentitiesOnly=yes)
fi
if [ "$BATCH" = 1 ]; then
  SSH+=(-o BatchMode=yes -o ConnectTimeout=20)
fi

mkdir -p "$DEST"
echo "[pull] $(date '+%Y-%m-%d %H:%M:%S') start"
if [ "$LIGHT" = 1 ]; then
  echo "[pull] light: $HOST:$REMOTE_DIR/data/{tidy_long,site_build,health} -> $DEST"
  SOURCES=("$HOST:$REMOTE_DIR/data/tidy_long" "$HOST:$REMOTE_DIR/data/site_build")
  FLAGS+=(--exclude=features_wide.parquet)
else
  echo "[pull] $HOST:$REMOTE_DIR/data/ -> $DEST"
  SOURCES=("$HOST:$REMOTE_DIR/data/")
fi
# one rsync per source: a folder named without a trailing slash is copied as that folder
for src in "${SOURCES[@]}"; do
  if ! rsync "${FLAGS[@]}" -e "${SSH[*]}" "$src" "$DEST"; then
    echo "[pull] rsync failed: is the Mini reachable, and is the key or password right?" \
         "(NBA_PROPS_MINI, NBA_PROPS_MINI_DIR, NBA_PROPS_MINI_KEY)" >&2
    exit 1
  fi
done
if [ "$LIGHT" = 1 ]; then
  # data/health exists on the Mini only once the health job has run. rsync exits 23 (partial
  # transfer) for a source folder that is not there; that is the only code accepted here, so a
  # dead connection (255) or any other failure still stops the pull.
  rc=0
  rsync "${FLAGS[@]}" -e "${SSH[*]}" "$HOST:$REMOTE_DIR/data/health" "$DEST" || rc=$?
  if [ "$rc" = 23 ]; then
    echo "[pull] data/health was not copied (rsync exit 23: most likely the folder is not on the Mini yet, the health job has not run); skipped"
  elif [ "$rc" != 0 ]; then
    echo "[pull] rsync failed on data/health (exit $rc)" >&2
    exit 1
  fi
fi
if [ "$LIGHT" = 0 ] && [ -f "$DEST/manifest.csv" ]; then
  echo "[pull] done; manifest rows: $(($(wc -l < "$DEST/manifest.csv") - 1))"
else
  echo "[pull] done"
fi
