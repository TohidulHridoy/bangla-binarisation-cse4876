#!/usr/bin/env bash
# Runs the whole study: data check, split, every config, the tables and the analysis.
# Safe to re-run: a config whose results already exist for every seed is skipped.
# Usage:  bash run_all.sh                      (every config)
#         bash run_all.sh configs/exp00_*.json  (only these, then the tables)
set -euo pipefail
cd "$(dirname "$0")"
MAIN=configs/exp01_ours.json

python scripts/prepare_data.py "$MAIN"

if [ ! -f data/splits/split.json ]; then
  python scripts/make_splits.py "$MAIN"
else
  python - "$MAIN" <<'EOF'
import json, sys
s = json.load(open("data/splits/split.json"))["group_seed"]; c = json.load(open(sys.argv[1]))["group_seed"]
assert s == c, ("data/splits/split.json was made with group seed %d but the configs use %d. "
                "Delete data/splits/split.json and results/*, then run again." % (s, c))
print("existing split matches the group seed (%d)" % s)
EOF
fi

CONFIGS=("$@")
if [ ${#CONFIGS[@]} -eq 0 ]; then CONFIGS=(configs/*.json); fi
for cfg in "${CONFIGS[@]}"; do
  todo=$(python - "$cfg" <<'EOF'
import json, sys, os
c = json.load(open(sys.argv[1]))
missing = [s for s in c["seeds"] if not os.path.exists("results/%s_seed%d/run_manifest.json" % (c["name"], s))]
print("yes" if missing else "no")
EOF
)
  if [ "$todo" = "yes" ]; then
    echo; echo "=== training $cfg"; python scripts/train.py "$cfg"
  else
    echo "=== $cfg already done, skipped"
  fi
done

mkdir -p paper/generated
python scripts/make_tables.py | tee paper/generated/make_tables_output.txt
python scripts/analyse_results.py
python scripts/extra_tests.py
python scripts/evaluate.py results/exp01_ours_seed0 | tee paper/generated/evaluate_exp01_ours_seed0.txt
