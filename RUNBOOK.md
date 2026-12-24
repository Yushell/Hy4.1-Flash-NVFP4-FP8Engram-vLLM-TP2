# Runbook: two-Spark TP2 window

Generic sequence for a machine pair that is otherwise idle. Replace `spark-a` (head) and `spark-b` (worker) with your
hostnames; the recipe scripts live in the repo root. Keep your own hostnames, stop/restore commands and disk
candidates in an untracked `runbook.local.md`.

Nothing here is automatic: every phase is run by hand, and the window owner decides when to stop the incumbent.

## Phase 0: preflight (read-only)

```bash
ssh spark-a 'free -g; df -BG /; ibdev2netdev | grep Up'
ssh spark-b 'free -g; df -BG /; ibdev2netdev | grep Up'
curl -s http://spark-a:8888/v1/models | head -c 600     # incumbent lane id/context to restore
ssh spark-a 'docker ps --format "{{.Names}} | {{.Status}}"'
ssh spark-b 'docker ps --format "{{.Names}} | {{.Status}}"'
```

Record the incumbent's served id, context window and container names before touching anything. Confirm the QSFP link
shows the same Up devices on both nodes and that the target port is free.

## Phase 1: make room

- Disk: need >= 190 GB free per node (165 GB model directory + 26 GB image + 20 GB reserve). Remove superseded images
  and caches only; keep the incumbent lane's current image and prepared data for rollback.
- Memory: stop the incumbent (its own stop command), then drop page cache on both nodes:
  `ssh <node> 'sync; echo 3 | sudo tee /proc/sys/vm/drop_caches'`.
- Check `free -g` shows >= 110 GB available on both nodes and `docker ps` shows no other model container.

## Phase 2: stage the image

```bash
docker pull vllm/vllm-openai:hy41-flash-arm64-cu130@sha256:bb5faa640fc35eaa108c1bf49c93d78a22e5274ff71e926c8e10bf93a9fac0a1
docker save <image> | ssh spark-b docker load      # if the worker pull is slow or blocked
```

Verify both nodes: `docker image inspect <image> --format '{{.Id}}'` prints the same image id.

Then build patch 0001 on BOTH nodes (the `-v` mount path is per-node):

```bash
./scripts/build_patches.sh                          # head
rsync -a --exclude .git patches/ <worker>:<repo>/patches/ && ssh <worker> 'cd <repo> && ./scripts/build_patches.sh'
```

## Phase 3: prepare the model directory (head)

```bash
cp config/recipe.env.example local.env    # edit WORKER_HOST, PORT, HOST
./scripts/prepare_model.sh                # 100 GB download + 127 GB streamed FP8 conversion, resumes on rerun
./scripts/sync_to_worker.sh               # rsync 165 GB to the worker (checks free space first)
```

Watch for: `low disk space` (free space below reserve), `download failed` (rerun resumes), conversion progress lines
(`rel err` printed per chunk; worst printed at DONE; abort threshold 5%). Expected wall time: 45 to 75 minutes total.

## Phase 4: boot

```bash
DRY_RUN=1 ./scripts/start.sh              # print both docker commands first
./scripts/start.sh
docker logs -f hy41-flash-tp2             # head
ssh spark-b docker logs -f hy41-flash-tp2 # worker (open a second terminal)
```

Gate on `curl -sf http://<head>:<port>/health` = 200 and `/v1/models` naming `hy4.1-flash`. First boot compiles
FlashInfer kernels; allow 10 to 25 minutes. Do not restart during compile. If a rank exits, read the worker's
`docker logs` while the failure is live (the container is removed on exit).

## Phase 5: verify and record

```bash
LANE_URL=http://<head>:<port> PER_CAT=5 TAG=run1 ./scripts/verify.sh
LANE_URL=http://<head>:<port> PER_CAT=5 TAG=run2 ./scripts/verify.sh
```

Discard the first pass after a boot and quote the second (or the median of two warm passes). Save the raw JSON in
`results/`, map each file in `results/README.md`, and copy the boot logs. Record per-category decode tok/s, auto scores,
long-read times and `MemAvailable` on both nodes.

## Phase 6: A/B ladder (only if phase 5 clears the gate)

One knob per boot, same-day control, temp 0, thinking off:

1. `DRAFT_TOKENS`: 3 (control) -> 5 -> 7 -> 0
2. `KV_CACHE_MEMORY`: 12G -> 16G -> 20G (read `MemAvailable` after each boot)
3. `MAX_NUM_BATCHED_TOKENS`: 4096 -> 2048 / 8192
4. Context profile: `MAX_MODEL_LEN=524288` or `1048576` with a matching KV cap

Record every arm, including rejected ones, in `CHANGELOG.md`.

## Phase 7: rollback

```bash
./scripts/stop.sh
ssh <both nodes> 'sync; echo 3 | sudo tee /proc/sys/vm/drop_caches'
<incumbent start command>                 # from phase 0
curl -s http://<head>:8888/v1/models      # confirm the incumbent id is back
<one short smoke request to the incumbent>
```

Restart any helper containers stopped in phase 1. Confirm the memory and container state match the phase 0 record.

## Judgment gate

Keep the recipe only if, against the one-Spark published rows on the same harness:

- coding, JSON, HTML or reasoning >= 1.5x the one-Spark row, and no core row below 1.2x;
- prompt reading >= 1.8x at 32K and above;
- smoke checks 7/7, including image input and tool calls;
- >= 15 GiB `MemAvailable` per node at the 12G KV profile;
- two warm passes within 5% of each other.

If the gate is missed or the build cannot reach a working server on the two-node path, roll back and record the
failure in `CHANGELOG.md` with the boot logs.

First-run outcome (2026-12-24, see README): smoke 7/7; prompt reading 1.5 to 2.0x (gate met); with
`DRAFT_TOKENS=7`, JSON 1.68x, reasoning 1.35x, coding 1.24x, HTML 1.23x vs one Spark (gate met on JSON, close on the
rest); prose/narrative/summary level or below (the "no core row below 1.2x" clause missed on prose, 0.98x);
`MemAvailable` 11 GiB on rank 0 (gate missed by 4 GiB). DRAFT=3 keeps prose and format at one-Spark levels but
gives up most of the structured-output gain. The recipe is published as a measured build with those trade-offs
spelled out, not as an unconditional replacement for a single-Spark lane.
