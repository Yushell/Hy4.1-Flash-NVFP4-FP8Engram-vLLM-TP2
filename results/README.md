# Results

Raw JSON from the verification runs goes here. Every published table row should map to a file and the command that
produced it.

To fill after the first run:

| File | Feeds | Command |
|---|---|---|
| `categories_tp2_off_c1_run1.json` | category bench, pass 1 | `python3 scripts/bench_categories.py $LANE_URL hy4.1-flash tp2 --thinking off --per-cat 5 --tag run1` |
| `categories_tp2_off_c1_run2.json` | category bench, pass 2 | same, `--tag run2` |
| `categories_tp2_off_c4_run1.json` | 4-stream aggregate | add `--concurrency 4` |
| `longread_*.txt` | long-document reading | `python3 scripts/long_read.py $LANE_URL 8000 32000 64000 118000` |
| `checks.txt` | smoke checks | `python3 scripts/check.py --base $LANE_URL` |
| `boot.log` / `worker-boot.log` | load time, memory lines | `docker logs hy41-flash-tp2` (head and worker) |

Keep failed arms too, with the arm name in the file name; a rejected knob is part of the record.
