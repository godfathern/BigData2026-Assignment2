#!/usr/bin/env bash
# Download GH Archive hour files (UTC) for a date range into a folder.
# Usage: scripts/download_gharchive.sh START_DATE END_DATE [OUT_DIR] [PARALLEL]
#   e.g. scripts/download_gharchive.sh 2026-08-01 2026-11-21 data/gharchive 8
# Files already downloaded are skipped, so the script can be rerun to resume or extend.
# Hours that GH Archive does not have (404) are listed in OUT_DIR/missing_hours.txt.
set -euo pipefail
START=${1:?start date YYYY-MM-DD}; END=${2:?end date YYYY-MM-DD}
OUT=${3:-data/gharchive}; PAR=${4:-8}
mkdir -p "$OUT"
python3 - "$START" "$END" > "$OUT/.urls.txt" <<'PY'
import sys, datetime as dt
s = dt.date.fromisoformat(sys.argv[1]); e = dt.date.fromisoformat(sys.argv[2])
# newest hours first, so the most recent weeks are usable early
d = e
while d >= s:
    for h in reversed(range(24)):
        print(f"{d.isoformat()}-{h}")
    d -= dt.timedelta(days=1)
PY
: > "$OUT/missing_hours.txt"
fetch() {
  local name=$1 out=$2 f="$2/$1.json.gz"
  [ -s "$f" ] && return 0
  if curl -sfL --retry 3 --retry-delay 2 -o "$f.part" "https://data.gharchive.org/$name.json.gz"; then
    mv "$f.part" "$f"
  else
    rm -f "$f.part"; echo "$name" >> "$out/missing_hours.txt"
  fi
}
export -f fetch
xargs -P "$PAR" -I{} bash -c 'fetch "$@"' _ {} "$OUT" < "$OUT/.urls.txt"
echo "done: $(ls "$OUT"/*.json.gz | wc -l) files, $(wc -l < "$OUT/missing_hours.txt") missing"
