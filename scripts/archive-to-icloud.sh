#!/bin/bash
# ============================================================================
# archive-to-icloud.sh - dated archives of the data that cannot be remade
# ============================================================================
# Copies three sets from the laptop's data/ folder into iCloud Drive, each as
# one compressed archive file with a small text file beside it:
#
#   raw     data/raw and data/manifest.csv   paid Odds API history, ESPN files
#   inplay  data/inplay                      paid in-play backfill
#   mini    data/mini                        the Mini's captures, as last pulled
#
# iCloud Drive is used as a place to drop archives, never as a working folder:
# nothing in data/ is moved, linked or changed. Each archive is built in a
# temporary folder on the laptop, read back and counted, copied to iCloud, and
# its checksum compared there, before any older archive is removed.
#
# A set is archived only when it changed: its fingerprint (number of files,
# total bytes, newest file time) is kept in the text file beside the archive,
# and a set whose fingerprint matches its newest archive is skipped. So raw and
# inplay are copied once, and mini after each pull that brought something new.
# The newest KEEP archives of a set are kept; older ones are removed, with
# their text files, only after the new one is verified.
#
# The Mini's own disk is not covered: its captures reach iCloud only after
# scripts/pull-from-mini.sh has run here. Run this after each pull.
#
# Usage, on the laptop from anywhere:
#   scripts/archive-to-icloud.sh             # archive every set that changed
#   scripts/archive-to-icloud.sh --dry-run   # say what would happen, write nothing
#   scripts/archive-to-icloud.sh --only mini # one set (raw, inplay or mini)
#   scripts/archive-to-icloud.sh --force     # archive even when unchanged
#
# Override with env vars if needed:
#   NBA_PROPS_ARCHIVE_DIR   where the archives go
#                           (default: iCloud Drive/nba-props-archive)
#   NBA_PROPS_DATA_DIR      the data folder to read (default: <repo>/data)
#   NBA_PROPS_ARCHIVE_KEEP  archives kept per set (default: 3)
#   NBA_PROPS_ZSTD_LEVEL    compression level, 1 to 19 (default: 9)
#
# To restore a set into a folder of your choice:
#   zstd -dc raw-YYYYMMDD-HHMMSS.tar.zst | tar -xf - -C /some/folder
# ============================================================================

set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
DATA="${NBA_PROPS_DATA_DIR:-$REPO/data}"
ICLOUD="$HOME/Library/Mobile Documents/com~apple~CloudDocs"
DEST="${NBA_PROPS_ARCHIVE_DIR:-$ICLOUD/nba-props-archive}"
KEEP="${NBA_PROPS_ARCHIVE_KEEP:-3}"
LEVEL="${NBA_PROPS_ZSTD_LEVEL:-9}"

SETS="raw inplay mini"
DRY=0
FORCE=0
ONLY=""

while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --force) FORCE=1 ;;
    --only)
      shift
      ONLY="${1:-}"
      ;;
    *)
      echo "[archive] unknown argument: $1" >&2
      exit 2
      ;;
  esac
  shift
done

# The members of a set, as paths under the data folder.
members_of() {
  case "$1" in
    raw) echo "raw manifest.csv" ;;
    inplay) echo "inplay" ;;
    mini) echo "mini" ;;
    *) return 1 ;;
  esac
}

if [ -n "$ONLY" ]; then
  if ! members_of "$ONLY" > /dev/null; then
    echo "[archive] --only takes raw, inplay or mini, not '$ONLY'" >&2
    exit 2
  fi
  SETS="$ONLY"
fi

case "$KEEP" in
  '' | *[!0-9]* | 0)
    echo "[archive] NBA_PROPS_ARCHIVE_KEEP must be a whole number of 1 or more" >&2
    exit 2
    ;;
esac

if ! command -v zstd > /dev/null; then
  echo "[archive] zstd not found: brew install zstd" >&2
  exit 1
fi
if [ ! -d "$DATA" ]; then
  echo "[archive] no data folder at $DATA" >&2
  exit 1
fi
if [ -z "${NBA_PROPS_ARCHIVE_DIR:-}" ] && [ ! -d "$ICLOUD" ]; then
  echo "[archive] iCloud Drive folder not found at $ICLOUD" >&2
  exit 1
fi

# Never archive into the folder being archived.
case "$(cd "$DATA" && pwd -P)/" in
  "$DEST"/*)
    echo "[archive] the data folder is inside the archive folder" >&2
    exit 1
    ;;
esac
case "$DEST/" in
  "$(cd "$DATA" && pwd -P)"/*)
    echo "[archive] the archive folder is inside the data folder" >&2
    exit 1
    ;;
esac

# Members of a set that exist, one per line.
present_members() {
  local m
  for m in $(members_of "$1"); do
    if [ -e "$DATA/$m" ]; then
      echo "$m"
    fi
  done
}

# "files bytes newest-time" over the regular files of a set.
fingerprint() {
  local present
  present="$(present_members "$1")"
  if [ -z "$present" ]; then
    echo "0 0 0"
    return
  fi
  # shellcheck disable=SC2086  # present is a list of paths without spaces
  (cd "$DATA" && find $present -type f ! -name .DS_Store -print0 |
    xargs -0 stat -f '%z %m' |
    awk '{n++; b+=$1; if ($2>m) m=$2} END {printf "%.0f %.0f %.0f\n", n, b, m}')
}

# The newest verified archive of a set (one that has its text file), or nothing.
newest_note() {
  local f last=""
  for f in "$DEST/$1"-*.txt; do
    [ -e "$f" ] || continue
    if [ -e "${f%.txt}.tar.zst" ]; then
      last="$f"
    fi
  done
  echo "$last"
}

human() {
  awk -v b="$1" 'BEGIN {
    if (b >= 1073741824) printf "%.1f GB", b / 1073741824
    else if (b >= 1048576) printf "%.0f MB", b / 1048576
    else printf "%.0f KB", b / 1024
  }'
}

WORK=""
cleanup() {
  if [ -n "$WORK" ] && [ -d "$WORK" ]; then
    rm -rf "$WORK"
  fi
}
trap cleanup EXIT

echo "[archive] from $DATA"
echo "[archive] to   $DEST"
if [ "$DRY" = 1 ]; then
  echo "[archive] dry run: nothing is written"
fi

FAILED=0
for NAME in $SETS; do
  PRESENT="$(present_members "$NAME" | tr '\n' ' ')"
  if [ -z "$PRESENT" ]; then
    echo "[archive] $NAME: nothing to archive (not in $DATA)"
    continue
  fi

  FP="$(fingerprint "$NAME")"
  NFILES="${FP%% *}"
  REST="${FP#* }"
  NBYTES="${REST%% *}"
  echo "[archive] $NAME: $NFILES files, $(human "$NBYTES")"

  NOTE="$(newest_note "$NAME")"
  if [ -n "$NOTE" ] && [ "$FORCE" = 0 ]; then
    OLD_FP="$(sed -n 's/^fingerprint: //p' "$NOTE")"
    if [ "$OLD_FP" = "$FP" ]; then
      echo "[archive] $NAME: unchanged since $(basename "${NOTE%.txt}.tar.zst"), skipped"
      continue
    fi
  fi

  STAMP="$(date +%Y%m%d-%H%M%S)"
  BASE="$NAME-$STAMP"
  if [ "$DRY" = 1 ]; then
    echo "[archive] $NAME: would write $BASE.tar.zst"
    continue
  fi

  mkdir -p "$DEST"
  # A copy that was interrupted last time is not an archive.
  rm -f "$DEST/$NAME"-*.partial

  WORK="$(mktemp -d "${TMPDIR:-/tmp}/nba-archive.XXXXXX")"
  FREE_KB="$(df -k "$WORK" | awk 'NR==2 {print $4}')"
  if [ "$((FREE_KB * 1024))" -lt "$NBYTES" ]; then
    echo "[archive] $NAME: not enough free space in $WORK to build it, skipped" >&2
    FAILED=1
    cleanup
    continue
  fi

  LOCAL="$WORK/$BASE.tar.zst"
  echo "[archive] $NAME: building $BASE.tar.zst"
  # shellcheck disable=SC2086  # PRESENT is a list of paths without spaces
  COPYFILE_DISABLE=1 tar -cf - --exclude .DS_Store -C "$DATA" $PRESENT |
    zstd -q -T0 "-$LEVEL" -o "$LOCAL"

  # Read it back: the whole file must decompress and hold every file.
  IN_TAR="$(zstd -dc "$LOCAL" | tar -tvf - | grep -c '^-' || true)"
  if [ "$IN_TAR" != "$NFILES" ]; then
    echo "[archive] $NAME: archive holds $IN_TAR files, expected $NFILES; not copied" >&2
    echo "[archive] $NAME: (did the folder change while it was being read?)" >&2
    FAILED=1
    cleanup
    continue
  fi

  SUM="$(shasum -a 256 "$LOCAL" | awk '{print $1}')"
  SIZE="$(stat -f '%z' "$LOCAL")"
  echo "[archive] $NAME: $(human "$SIZE") compressed, copying"
  cp "$LOCAL" "$DEST/$BASE.tar.zst.partial"
  SUM_THERE="$(shasum -a 256 "$DEST/$BASE.tar.zst.partial" | awk '{print $1}')"
  if [ "$SUM" != "$SUM_THERE" ]; then
    echo "[archive] $NAME: the copy does not match; removed, older archives kept" >&2
    rm -f "$DEST/$BASE.tar.zst.partial"
    FAILED=1
    cleanup
    continue
  fi
  mv "$DEST/$BASE.tar.zst.partial" "$DEST/$BASE.tar.zst"
  {
    echo "set: $NAME"
    echo "made: $STAMP"
    echo "members: $PRESENT"
    echo "fingerprint: $FP"
    echo "files: $NFILES"
    echo "bytes: $NBYTES"
    echo "archive_bytes: $SIZE"
    echo "sha256: $SUM"
  } > "$DEST/$BASE.txt"
  cleanup
  echo "[archive] $NAME: done, $BASE.tar.zst verified"

  # Only now remove older archives, keeping the newest KEEP.
  COUNT=0
  for f in "$DEST/$NAME"-*.txt; do
    [ -e "$f" ] || continue
    COUNT=$((COUNT + 1))
  done
  DROP=$((COUNT - KEEP))
  for f in "$DEST/$NAME"-*.txt; do
    [ "$DROP" -gt 0 ] || break
    [ -e "$f" ] || continue
    echo "[archive] $NAME: removing old $(basename "${f%.txt}.tar.zst")"
    rm -f "${f%.txt}.tar.zst" "$f"
    DROP=$((DROP - 1))
  done
done

if [ "$FAILED" = 1 ]; then
  echo "[archive] finished with problems, see above" >&2
  exit 1
fi
echo "[archive] finished"
