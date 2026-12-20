#!/usr/bin/env bash
# Download mlx-community/Qwen4-35B-A3B-oQ4e-mtp at a pinned revision, resumable, and check the
# sha256 of every large file against oq4e-manifest.txt. Stops before a file that would leave
# less than 30 GB free on the home volume.
#   mlx/build/download-oq4e.sh DEST_DIR [MANIFEST]
set -u
REPO=mlx-community/Qwen4-35B-A3B-oQ4e-mtp
REV=b2ba2a33a33b9885ec2795ad418bcf54735499d1
DEST="$1"
MANIFEST="${2:-$(dirname "$0")/oq4e-manifest.txt}"
mkdir -p "$DEST"
free_gb() { df -g ~ | awk 'NR==2 {print $4}'; }
while read -r path size oid; do
  [ "$path" = ".gitattributes" ] && continue
  target="$DEST/$path"
  if [ -f "$target" ] && [ "$(stat -f %z "$target")" = "$size" ]; then
    echo "have $path"
  else
    have=0; [ -f "$target" ] && have=$(stat -f %z "$target")
    need_gb=$(( (size - have) / 1000000000 + 1 ))
    if [ $(( $(free_gb) - need_gb )) -lt 30 ]; then
      echo "STOP: $path needs ${need_gb} GB, free $(free_gb) GB, floor 30 GB"; exit 2
    fi
    echo "get $path ($size bytes)"
    for attempt in 1 2 3 4 5; do
      curl -sSL --fail -C - -o "$target" "https://huggingface.co/$REPO/resolve/$REV/$path" && break
      echo "retry $attempt for $path"; sleep 5
    done
  fi
  if [ "$oid" != "-" ]; then
    got=$(shasum -a 256 "$target" | cut -d' ' -f1)
    if [ "$got" = "$oid" ]; then echo "ok sha256 $path"; else echo "BAD sha256 $path: $got"; exit 3; fi
  fi
  echo "free now $(free_gb) GB"
done < "$MANIFEST"
echo "DONE"
