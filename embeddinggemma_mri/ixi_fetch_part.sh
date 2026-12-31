#!/usr/bin/env bash
# usage: ixi_fetch_part.sh URL PARTFILE START END   (inclusive byte range; resumable by appending)
# Stops (exit 255) when free space on the target disk is below MINFREE_MB + 500 MB.
url=$1; out=$2; s=$3; e=$4; want=$((e-s+1)); MINFREE_MB=${MINFREE_MB:-6144}
for try in $(seq 1 200); do
  have=$(stat -c %s "$out" 2>/dev/null || echo 0)
  [ "$have" -eq "$want" ] && exit 0
  if [ "$have" -gt "$want" ]; then rm -f "$out"; have=0; fi
  av=$(df -BM --output=avail "$(dirname "$out")" | tail -1 | tr -dc 0-9)
  if [ "$av" -lt $((MINFREE_MB+500)) ]; then echo "LOW DISK ${av}M: part $out stopped" >&2; exit 255; fi
  curl -fsS -A "curl/8" --connect-timeout 30 --speed-limit 1000 --speed-time 60 \
       -r $((s+have))-$e "$url" >> "$out" 2>/dev/null
  sleep 2
done
echo "PART FAILED $out" >&2; exit 1
