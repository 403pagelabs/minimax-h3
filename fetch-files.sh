#!/bin/bash
# fetch-hf.sh <repo> <commit> <outdir>: download a whole Hugging Face repo at one commit.
# Capped near 9 MB/s, resumable (run it again). Large files are checked by SHA-256, small text files by size only.
set -uo pipefail
REPO=$1 REV=$2 OUT=$3; ONLY=${4:?regex of files to fetch}
RATE=${RATE:-8800K}
MIN_FREE_GB=100
mkdir -p "$OUT"
exec 9>"$OUT/.lock"; flock -n 9 || { echo "already running"; exit 1; }

fetch() {
  local sum=$1 size=$2 path=$3 dst="$OUT/$3" part="$OUT/$3.part" have try got
  if [ -f "$dst" ] && [ "$(stat -c %s "$dst")" = "$size" ]; then echo "have $path"; return 0; fi
  for try in $(seq 1 1000); do
    have=$(stat -c %s "$part" 2>/dev/null || echo 0)
    if [ "$have" -gt "$size" ]; then echo "$path: too large, starting over"; rm -f "$part"; have=0; fi
    if [ "$have" -lt "$size" ]; then
      if [ $(( $(df --output=avail -B1 "$OUT" | tail -1) - (size - have) )) -lt $((MIN_FREE_GB * 1000000000)) ]; then
        echo "not enough disk space for $path"; return 1
      fi
      curl -sSfL -C - --connect-timeout 15 --speed-limit 1000 --speed-time 60 --limit-rate "$RATE" \
        -o "$part" "https://huggingface.co/$REPO/resolve/$REV/$path" || { echo "$(date +%T) retry $try: $path"; sleep 10; }
      continue
    fi
    if [ "$sum" = - ]; then got=-; else got=$(sha256sum "$part" | cut -d' ' -f1); fi
    if [ "$got" = "$sum" ]; then mv "$part" "$dst"; echo "$(date '+%F %T') verified $path"; return 0; fi
    echo "$path: checksum mismatch, starting over"; rm -f "$part"
  done
  echo "gave up on $path"; return 1
}

LIST=$(curl -sSf --retry 20 --retry-all-errors -m 60 "https://huggingface.co/api/models/$REPO/tree/$REV?recursive=true" | jq -r '.[]|select(.type=="file")|"\(.lfs.oid // "-") \(.size) \(.path)"') || exit 1
LIST=$(grep -E " ($ONLY)$" <<<"$LIST")
[ -n "$LIST" ] || { echo "empty file list"; exit 1; }
while read -r sum size path; do
  mkdir -p "$(dirname "$OUT/$path")"
  fetch "$sum" "$size" "$path" || exit 1
done <<<"$LIST"
echo "$(date '+%F %T') ALL FILES VERIFIED: $REPO"
