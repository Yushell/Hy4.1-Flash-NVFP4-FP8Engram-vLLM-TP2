# Results

Raw JSON and logs from the 2026-12-24 run (measurement first boot not counted; draft-3 rows quote both passes).

| File | Content | Command |
|---|---|---|
| `checks.txt` | smoke checks, 7/7 | `python3 scripts/check.py --base $LANE_URL --model hy4.1-flash` |
| `categories_tp2_off_c1_run1.json` | category bench, draft 3, pass 1 | `python3 scripts/bench_categories.py $LANE_URL hy4.1-flash tp2 --thinking off --per-cat 5 --tag run1` |
| `categories_tp2_off_c1_run2.json` | category bench, draft 3, pass 2 | same, `--tag run2` |
| `categories_tp2_off_c1_d7.json` | category bench, draft 7, full pass | `DRAFT_TOKENS=7`, same with `--tag d7` |
| `bench-run1.log`, `bench-run2.log`, `bench-d7full.log` | per-prompt console output of the three passes | captured with `> results/bench-*.log` |
| `bench-d7.log` | draft 7 quick arm (`--only coding,html,json,prose --per-cat 3`) | not quoted in README |
| `longread.txt` | prompt-reading probe at 7.2K / 28.5K / 57K / 105.3K tokens | `MODEL=hy4.1-flash python3 scripts/long_read.py $LANE_URL 8000 32000 64000 118000` |
| `models.json` | `/v1/models` response (served id, context) | `curl $LANE_URL/v1/models` |
| `boot-head.log`, `boot-worker.log` | full container logs of the draft-7 boot (local evidence, kept out of git) | `docker logs hy41-flash-tp2` on both nodes |

README table mapping: category rows come from the three `categories_*.json` files (`summary.<cat>.decode_med_tok_s`);
prompt reading from `longread.txt`; smoke from `checks.txt`; memory/boot from the boot logs and `free -g`.

Arm history: boot 1 failed validation (`DFly does not support quantized draft weights`, patch 0001 not yet applied);
boot 2 loaded but showed the reasoning-parser misclassification with `reasoning_effort: "none"` (patch 0002 not yet
applied; workaround `chat_template_kwargs: {"reasoning_effort": "no_think"}` passed all checks); boot 3 with both
patches: 7/7 smoke, draft-3 two passes, long-read; boot 4 (draft 7): full category pass and quick arm.
