#!/bin/bash
# Starts Lin's patient 107 runs after the thesis campaign (systemd unit bao-campaign) ends:
# a short real-data check first, then the grid with up to 5 restarts, then COMPARISON.md.
# Finished runs are skipped on restart. Never powers off.
cd "$(dirname "$0")/.." || exit 1
PY=../.venv/bin/python
OUT=logs/queue_lin.out
export PYTHONDONTWRITEBYTECODE=1
echo "$(date) waiting for the thesis campaign (unit bao-campaign)" >> "$OUT"
while systemctl --user is-active -q bao-campaign; do sleep 30; done
echo "$(date) thesis campaign finished; real-data check (L3, n=5, 300 s)" >> "$OUT"
CHECK=logs/smoke_runs.csv
rm -f "$CHECK"
"$PY" experiments/run_lin.py --n 5 --variants L3 --time-limit 300 --out "$CHECK" >> "$OUT" 2>&1
if ! "$PY" -c "
import pandas as pd
d = pd.read_csv('$CHECK')
assert not d.status.astype(str).str.startswith('FAILED').any(), d.status.tolist()
print('check ok:', d.status.tolist(), d.rows_H.tolist(), d.Lv.tolist(), d.Uv.tolist())
" >> "$OUT" 2>&1; then
  echo "$(date) real-data check FAILED; Lin grid not started" >> "$OUT"
  exit 1
fi
missing() {
  "$PY" - <<'P'
import pandas as pd, pathlib
p = pathlib.Path('experiments/results/runs.csv')
done = set()
if p.exists():
    d = pd.read_csv(p)
    d = d[~d.status.astype(str).str.startswith('FAILED')]
    done = {(int(n), v) for n, v in zip(d.n, d.variant)}
print(sum((n, v) not in done for n in (3, 4, 5, 7, 9) for v in ('L0', 'L1', 'L2', 'L3', 'L4')))
P
}
for restart in 0 1 2 3 4 5; do
  "$PY" experiments/run_lin.py >> "$OUT" 2>&1
  m=$(missing)
  echo "$(date) run_lin exited; runs missing: $m; restart count: $restart" >> "$OUT"
  [ "$m" = "0" ] && break
  sleep 30
done
"$PY" experiments/run_lin.py --compare >> "$OUT" 2>&1
echo "$(date) comparison exit $?; machine stays on" >> "$OUT"
