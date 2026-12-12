# Operator UI in Docker

One container serves the **operator console** at `http://localhost:8080/` and the read-only **presenter view** for
the projector at `http://localhost:8080/present`.

```bash
docker compose up --build                        # dry run: simulated arm and cameras, safe anywhere
UI_ARGS="--fallback" docker compose up --build   # live cell, both stages scripted
UI_ARGS="--live --stage1 learned --groot-host <brev-ip>" docker compose up   # learned stage 1
docker compose down                              # stops with SIGINT, so the UI triggers its E-STOP first
```

- **Live mode** reads `CELL_HOST`, `CELL_PORT` and `CELL_TOKEN` (and `GROOT_API_TOKEN`) from the repo's `.env`.
  Only those four go into the container; the image never contains `.env`.
- **Safety:** live motion still needs everything PLAN.md asks for (safety review, someone at the emergency stop,
  measured `config/floor.json` and `config/gripper.json`, saved poses). Docker changes none of that.
- **Network:** the container reaches the cell over normal outbound TCP, so no host networking is needed. The console
  has no login and can start the arm, so it is published on `127.0.0.1` only. `UI_BIND=0.0.0.0` shares it with the
  network, for example a second laptop on the projector.
- **Config and data:** `config/` is mounted read-only, so re-measured `floor.json`, `gripper.json` and new poses are
  picked up on the next `docker compose up` without a rebuild. `data/` is mounted read-write for skill logs.
- **Pipeline panel:** copy `pipeline_status.json` from the Brev box into `data/` and add
  `--pipeline-status data/pipeline_status.json` to `UI_ARGS`.
- **Port:** `UI_PORT=8090 docker compose up` if 8080 is taken.
