#!/usr/bin/env bash
# Download IXI T1/T2/PD archives + demographics (CC BY-SA 3.0, no registration).
# v1 (single curl -C - stream): 10-50 KB/s on a lossy path -> abandoned.
# v2 (16 MB byte-range parts, NCONN parallel connections, assemble tar, extract,
#     delete tar): used for T1 (see log).
# v3 (this file; used for the rest of T2 and for PD after a disk warning):
#     same resumable part download, but the tar is never assembled. Pass 1 streams
#     the parts through sha256 + a member-name check; pass 2 streams them into
#     tar -x and deletes each part as soon as it has been read, so peak extra disk
#     per archive is about the archive size. Free space is checked before each
#     archive and inside every part fetch; the script stops rather than let free
#     space go below MINFREE_MB. MRA and DTI are NOT downloaded.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="${MRI_EVAL_DATA_DIR:-$HERE/../data}/ixi"
BASE=https://biomedic.doc.ic.ac.uk/brain-development/downloads/IXI
NCONN=${NCONN:-16}
export MINFREE_MB=${MINFREE_MB:-6144}
CH=$((16*1024*1024))
mkdir -p "$ROOT/meta"
ts(){ date -u +%FT%TZ; }
avail(){ df -BM --output=avail "$ROOT" | tail -1 | tr -dc 0-9; }
echo "[$(ts)] start v3 NCONN=$NCONN MINFREE_MB=$MINFREE_MB; free: $(avail)M"
if [ "$(stat -c %s "$ROOT/meta/IXI.xls" 2>/dev/null || echo 0)" != 210432 ]; then
  curl -fsSL -A "curl/8" -C - --retry 20 --retry-delay 10 -o "$ROOT/meta/IXI.xls" "$BASE/IXI.xls"
fi
declare -A SIZE=( [T1]=4840816640 [T2]=3853445120 [PD]=4068966400 )
for s in ${SEQS:-T1 T2 PD}; do
  d="$ROOT/$s"; pd="$ROOT/.parts_$s"
  if [ -f "$d/.extracted_ok" ]; then echo "$s already extracted"; continue; fi
  mkdir -p "$d" "$pd"
  tot=${SIZE[$s]}; np=$(( (tot+CH-1)/CH ))
  have=$(du -sb "$pd" | cut -f1); need=$(( (tot-have)/1048576 + 300 )); [ $need -lt 300 ] && need=300
  if [ $(( $(avail) - need )) -lt "$MINFREE_MB" ]; then
    echo "[$(ts)] $s NOT STARTED: free $(avail)M - needed ${need}M < ${MINFREE_MB}M. STOP."; break
  fi
  echo "[$(ts)] $s: $np parts, ${need}M still needed, free $(avail)M"
  for i in $(seq 0 $((np-1))); do
    a=$((i*CH)); b=$((a+CH-1)); [ $b -ge $tot ] && b=$((tot-1))
    printf '%s %s %s %s\n' "$BASE/IXI-$s.tar" "$pd/$(printf %05d $i)" $a $b
  done | xargs -P "$NCONN" -n 4 bash "$HERE/ixi_fetch_part.sh"
  got=$(cat "$pd"/* | wc -c)
  if [ "$got" != "$tot" ]; then echo "[$(ts)] $s INCOMPLETE $got / $tot (re-run to resume). STOP."; break; fi
  echo "[$(ts)] $s downloaded $got bytes sha256 $(cat "$pd"/* | sha256sum | cut -d' ' -f1)"
  # only plain files with simple names (and ./) are accepted as members
  lst=$(cat "$pd"/* | tar -tvf - | awk '{print $1, $NF}')
  n=$(printf '%s\n' "$lst" | wc -l)
  bad=$(printf '%s\n' "$lst" | grep -vE '^-[rwx-]+ (\./)?[A-Za-z0-9._-]+$' | grep -vE '^d[rwx-]+ \./?$' | head -5)
  if [ -n "$bad" ]; then echo "$s SUSPICIOUS MEMBERS, not extracting:"; echo "$bad"; continue; fi
  if for p in "$pd"/*; do cat "$p" && rm -f "$p"; done | tar -xf - -C "$d" --no-same-owner --no-same-permissions; then
    m=$(find "$d" -type f -name '*.nii.gz' | wc -l)
    echo "[$(ts)] $s extracted: $n members, $m nii.gz"
    if [ "$m" = "$n" ]; then touch "$d/.extracted_ok"; rmdir "$pd"; echo "$s part files deleted"; else echo "$s COUNT MISMATCH"; fi
  else echo "$s EXTRACT FAILED (parts consumed; delete $d contents and re-run)"; fi
  echo "free: $(avail)M"
done
echo "[$(ts)] ALL DONE"
