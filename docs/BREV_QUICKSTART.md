# Brev quickstart (GPU A: GR00T + Flora; GPU F: Isaac Sim)

Lines starting with `#` are notes, not commands. **`[rev]`** marks what the verification pass changed or added
(12 Dec, after a simulated fresh-box run of every step below; still nothing has run on a real GPU).

Secrets never go on a command line, in chat or in the repo. `.env` never goes to a Brev box.

## Before you launch
- **Instances:** RTX PRO 6000 (96 GB), in VM mode (the scripts need sudo and apt), Ubuntu 22.04 or 24.04.
- **[rev] NVIDIA driver ≥ 580.95 on both boxes.** Check it with `nvidia-smi` right after you first log in.
  With a 570 driver, GR00T still works, but Flora's Rewarder doesn't: its vllm 0.33.0 pins torch 2.14, a CUDA 13
  build. Isaac Sim 6.2 on F needs ≥ 580.95 too. If the image has an older driver, pick another image.
- **[rev] Disk:**
  - **GPU A: 500 GB.** All of Flora's weights are ~186 GB, the environments ~45 GB and the GR00T models ~12 GB.
    Add the episodes and 3 checkpoints per run. A Cosmos Transfer test on A adds ~50 GB.
  - With 300 GB on A, download only the Rewarder's weights (A5).
  - **GPU F: 100 GB or more.**
  - If the big disk is `/ephemeral`, it may be wiped when the instance stops.
- **Branch:** these fixes are on `yubo/brev-setup` (on GitHub). Once it's merged, use `main`.
  **[rev]** The branch now includes main up to `cbbe4cd`: the cam1 crop (PR #7) and the converter's frame size
  (PR #8). So the training data is cropped and sized the way the live policy sees it.
  - If main changes the converter or `config/cameras.json` again, merge main into the branch, or use main once
    this branch is merged. Do it before run 1.

---

## GPU A: GR00T N1.7, Flora, inference server

### A0. On your laptop
```bash
brev ls                                   # the instance name; `brev refresh` if ssh can't find it
ssh-add -l                                # your GitHub key must be listed (else: ssh-add ~/.ssh/id_ed25519)
BOX=<GPU A instance name>
ssh $BOX 'mkdir -p -m 700 ~/.config/forgis'
scp /path/to/team_key.json $BOX:.config/forgis/team_key.json      # outside the repo, never in ~/forgis-hack
ssh $BOX 'chmod 600 ~/.config/forgis/team_key.json'
ssh -A $BOX                               # -A lets the box clone from GitHub with your key; nothing is stored there
nvidia-smi | head -4                      # [rev] on the box: "Driver Version" must be >= 580.95
```

### A1. On the box: the repo
```bash
command -v tmux >/dev/null || { sudo apt-get update && sudo apt-get -o DPkg::Lock::Timeout=600 install -y tmux; }   # [rev] fresh box
tmux new -s a                             # reattach after a disconnect: tmux attach -t a
git clone git@github.com:Stanleyhoo1/forgis-hack.git ~/forgis-hack     # type "yes" at GitHub's host-key prompt
cd ~/forgis-hack && git checkout yubo/brev-setup                       # skip once it's merged to main
```
If the box can't clone (the repo is private and your key has no access), copy the repo from **your laptop**
instead. Your laptop's checkout must be on the right branch.
```bash
rsync -a --exclude .env --exclude '.env.*' --exclude '*venv*' --exclude data --exclude '*team_key*' \
  ~/forgis-hack/ $BOX:forgis-hack/
```

### A2. Secrets (typed without echo, stored in a chmod-600 file outside the repo)
**[rev]** Paste this first line **on its own**, press Enter, then paste the token at the `HF_TOKEN:` prompt. If you
pasted more lines with it, the prompt could swallow the next line as the "token".
```bash
(umask 077; read -rsp 'HF_TOKEN: ' T && echo && printf 'export HF_TOKEN=%q\nexport GROOT_API_TOKEN=%s\n' "$T" "$(openssl rand -hex 16)" > ~/.config/forgis/secrets.env)
```
Then:
```bash
grep -q forgis/secrets.env ~/.bashrc || echo '[ -f ~/.config/forgis/secrets.env ] && . ~/.config/forgis/secrets.env' >> ~/.bashrc
. ~/.config/forgis/secrets.env && [ -n "$HF_TOKEN" ] && [ -n "$GROOT_API_TOKEN" ] && echo "secrets loaded"
```
- **HF_TOKEN** must be a read token from an HF account that has accepted the licence of `nvidia/Cosmos-Reason2-2B`.
  That model is GR00T's gated backbone (auto-approved). For Reason 2 serving, the account also needs
  `nvidia/Cosmos-Reason2-8B`.
- **GROOT_API_TOKEN** is a fresh random value. **[rev]** Running the first line again makes a new one, so copy it
  to the laptop again.
- The laptop that runs the operator UI (Yubo's) needs the same GROOT_API_TOKEN in its `.env`. To copy it without
  printing it, run this on that laptop (**[rev]** the leading `echo` keeps the line separate; the last line wins):
  `{ echo; ssh <GPU A> "sed -n 's/^export //p' ~/.config/forgis/secrets.env | grep '^GROOT_API_TOKEN='"; } >> ~/forgis-hack/.env`
- **[rev]** That laptop needs ssh access to A for this, and for the port 5555 tunnel in A7. Either log it into the
  same Brev org (`brev login`, then `brev refresh`), or append its **public** key to `~/.ssh/authorized_keys` on A.

### A3. Install (about 20-40 min; safe to re-run)
```bash
bash scripts/setup_brev.sh --dry-run | grep -m 2 DATA_ROOT; df -h ~   # [rev] DATA_ROOT must be on the big disk
bash scripts/setup_brev.sh --persist-env 2>&1 | tee ~/setup_brev.log
exec bash                                                       # new shell: loads brev_env.sh and secrets.env
cd ~/forgis-hack && echo "$DATA_ROOT $GR00T_DIR $FLORA_DIR"     # all three must be set
```
- **[rev]** If DATA_ROOT landed on the wrong disk, run `export DATA_ROOT=<folder on the big disk>` before the
  install. That includes `/ephemeral/...` if you may stop the instance.
- The script installs apt packages, uv and gcloud, the repo `.venv`, Isaac-GR00T (`uv sync`), and Flora's two venvs.
- In the groot step it prints **"GR00T smoke OK"**.
- If it stops, it names the component it stopped in. Fix the cause and run the same command again.

### A4. Episodes access (team key)
```bash
gcloud auth activate-service-account --key-file ~/.config/forgis/team_key.json
gcloud storage ls "$GCS_SRC" | head                             # GCS_SRC=gs://hackathon-nvidia/UR12e_2
```
- The bucket also holds the organisers' 9-11 Dec test episodes. Don't train on them: run pipeline.sh with
  `GCS_EXCLUDE='^(\.store_check/|UR12e_2-2026120|UR12e_2-2026121[01]-)'`.

### A5. Start the Flora download (in the background; it resumes if interrupted)
**[rev]** Pick one:
```bash
# A 500 GB disk: everything, ~186 GB (Rewarder + TempSeg + Captioner)
nohup bash scripts/setup_brev.sh --only flora-weights > "$DATA_ROOT/flora_weights.log" 2>&1 &
# A 300 GB disk: only the Rewarder, ~56 GB. That's all pipeline.sh needs with NO_CAPTIONS=1.
FLORA_PARTS=rewarder nohup bash scripts/setup_brev.sh --only flora-weights > "$DATA_ROOT/flora_weights.log" 2>&1 &
```
```bash
tail -f "$DATA_ROOT/flora_weights.log"                          # Ctrl-C stops the tail, not the download
```
- **[rev] Time:** about 30 min at 100 MB/s; an hour or more on a slower link. `du -sh "$HF_HOME" "$FLORA_MODEL_CACHE"`
  shows progress.
- **[rev]** It refuses to start if the download would leave less than 40 GiB free, and names the options.
- The weights go to `$HF_HOME` and `$FLORA_MODEL_CACHE`, both on `$DATA_ROOT`, not `~/.cache`.
- **[rev]** Let it finish before pipeline.sh runs Flora (step 3). Otherwise the Rewarder starts the same download
  itself.

### A6. GR00T import/smoke check
```bash
(cd "$GR00T_DIR" && uv run python ~/forgis-hack/scripts/groot_smoke.py)
```
- Expect `... NVIDIA RTX PRO 6000 ... (sm_120)` and then `GR00T smoke OK`.

### A7. Inference server test (base model; this also checks HF access to the gated backbone)
In tmux window 1 (`Ctrl-b c`):
```bash
echo "$GR00T_DIR ${GROOT_API_TOKEN:+token-set}"                 # [rev] must print the path AND token-set, else: . ~/.bashrc
cd "$GR00T_DIR" && uv run python ~/forgis-hack/scripts/groot_server.py \
  --model-path nvidia/GR00T-N1.7-3B --embodiment-tag OXE_DROID_RELATIVE_EEF_RELATIVE_JOINT --port 5555
```
- Wait for `Server is ready and listening`. **[rev]** The first run downloads ~7-12 GB: the 3B model plus the
  gated backbone.

Back in window 0 (`Ctrl-b 0`):
```bash
cd ~/forgis-hack && .venv/bin/python -c "import os; from forgis.groot_client import GrootPolicy as G; print('ping', G('127.0.0.1', 5555, api_token=os.environ.get('GROOT_API_TOKEN')).ping(), 'wrong token refused', not G('127.0.0.1', 5555, api_token='wrong').ping())"
```
- Expect `ping True wrong token refused True`. **[rev]** The second check proves that the server enforces the
  token.
- Then stop the server with Ctrl-C in window 1. **[rev]** Keep it stopped while pipeline.sh runs: Flora's Rewarder
  takes 88% of the GPU, and training takes most of the rest.

When there's a trained checkpoint, start the real server the same way (**[rev]** `ls -d "$DATA_ROOT"/work/run/*/checkpoint-*`
lists them). Alternatively, `RESTART_SERVER=1` on `pipeline.sh` starts it itself.
```bash
cd "$GR00T_DIR" && uv run python ~/forgis-hack/scripts/groot_server.py --model-path "$DATA_ROOT/work/run/run1/checkpoint-<N>" \
  --embodiment-tag NEW_EMBODIMENT --modality-config-path ~/forgis-hack/config/groot/ur12e_config.py --port 5555
```
- From a laptop, open a tunnel with `ssh -N -L 5555:127.0.0.1:5555 <GPU A>`, then use host `127.0.0.1`, port 5555.
- Or open TCP 5555 in the Brev console. The token is still required either way.

### A8. The one-line check
```bash
bash ~/forgis-hack/scripts/setup_brev.sh --check && echo READY
```
- **`Summary: 0 failure(s)` followed by `READY`** means all of these are OK:
  - the GPU and tools;
  - GR00T, with its smoke test;
  - **[rev]** both Flora venvs, with torch able to use the GPU;
  - the repo venv;
  - HF auth and gcloud auth.
- Warnings are allowed. For example:
  - "Flora weights still downloading" until A5 finishes;
  - **[rev]** "Flora Rewarder weights on disk ... enough for NO_CAPTIONS=1" after a Rewarder-only download.
  - **[rev]** Don't ignore an `NVIDIA driver ... < 580` warning (see "Before you launch").

### Pipeline (once there are episodes; from `~/forgis-hack`, in tmux)
```bash
SKIP="3 6" bash scripts/pipeline.sh "$DATA_ROOT/work" 2>&1 | tee "$DATA_ROOT/plumbing.log"                     # plumbing: rsync, convert, GR00T stats
NO_CAPTIONS=1 bash scripts/pipeline.sh "$DATA_ROOT/work" --experiment-name run1 2>&1 | tee "$DATA_ROOT/run1.log"   # [rev] run 1
```
- **[rev] Run 1 takes about 1-3 h,** mostly training. It hasn't been timed on our data.
  - The default is 5000 steps at batch 32. By GR00T's README numbers for this GPU, that's ~30 min of pure GPU
    time; video decoding usually adds more.
  - NVIDIA's table said 2-3 h (≤ 4 h) for 300 × 20 s episodes.
  - Progress is in `$DATA_ROOT/work/pipeline_status.json` and the log.
- **[rev] Run 2 (03:30):** the same command with `--experiment-name run2`. Without a new name, run 2 writes
  `checkpoint-1000` ... into the same folder as run 1: GR00T then starts fresh and **overwrites run 1's
  checkpoints**.
- **[rev] Disk:** each run keeps its last 3 checkpoints, an estimated 10-20 GB each with optimizer state. Watch
  `df -h "$DATA_ROOT"`. Adding `--save-only-model` makes them smaller (they can't be resumed then).
- **[rev]** On this branch, a rerun after a crash in Flora's Rewarder no longer stops at step 3 with
  "new_rewards.jsonl exists".
- The Flora Captioner reloads both models for every video, so it takes minutes per episode. Keep `NO_CAPTIONS=1`
  unless there are hours to spare.
- For run 2+sim, add `SIM_DATASET=<dir>`. **[rev]** First read the open issue under F3.
- **[rev]** Cosmos Transfer (the 22:00 decision) has its own runbook: `docs/TRANSFER_RUN.md` (branch `yubo/transfer-hook`). It needs
  A idle: no training and no Flora.

---

## GPU F: Isaac Sim twin (stage-1 sim episodes)

F needs no tokens, no `team_key.json` and no `.env` for the sim itself.

### F0. Laptop
```bash
BOXF=<GPU F instance name>
ssh -A $BOXF
nvidia-smi | head -4                      # [rev] "Driver Version" must be >= 580.95 for Isaac Sim 6.2
```

### F1. Box: repo and install (**[rev]** about 30-45 min in all; an estimate)
```bash
command -v tmux >/dev/null || { sudo apt-get update && sudo apt-get -o DPkg::Lock::Timeout=600 install -y tmux; }   # [rev]
tmux new -s f
git clone git@github.com:Stanleyhoo1/forgis-hack.git ~/forgis-hack && cd ~/forgis-hack
git checkout yubo/brev-setup                       # [rev] same branch as A (has sim/ and setup_brev.sh); skip once merged
bash sim/isaac/setup_gpu_box.sh --dry-run          # pre-checks: driver >= 580.95, Vulkan ICD, glibc >= 2.35, disk
bash sim/isaac/setup_gpu_box.sh --warmup --sim-venv
```
- `--warmup` compiles the shader cache once, which takes 5-15 min.
- If the pre-check says "no nvidia_icd.json", the image has a compute-only driver. Use a Brev image with the full
  NVIDIA driver, or the container route: `bash sim/isaac/setup_gpu_box.sh --container`, which prints the docker
  command.
- If the driver is older than 580.95, change the image or driver. Do not use `--force`.

### F2. Smoke test (the F gate: "Isaac Sim runs the arm ... cam2 matches cam2.json")
```bash
source ~/isaac-venv/bin/activate && cd ~/forgis-hack
python sim/isaac/smoke_test.py --out ~/sim_out/smoke; echo "exit $?"
```
- **`exit 0`** means it passed.
- It writes `~/sim_out/smoke/report.json` (PASS/FAIL per check), `cam2.png` and `cam2_overlay.png`.
- It takes about 3-5 min once warm.

### F3. Episodes, then the dataset for GPU A
```bash
python sim/isaac/gen_episodes.py --n 20 --out ~/sim_out/stage1 --seed 1 --cam1 render      # first 20, check them
# [rev] then 500 as 4 parallel shards into the same folder (~25-45 min; ~1-2 h as one process; ~9 GB of frames):
for k in 0 1 2 3; do nohup python sim/isaac/gen_episodes.py --n 500 --out ~/sim_out/stage1 --seed 1 --cam1 render --shard $k/4 > ~/sim_out/gen_$k.log 2>&1 & done; wait
sim/.venv/bin/python sim/isaac/write_dataset.py --frames ~/sim_out/stage1 --dataset ~/sim_out/lerobot_sim_stage1
```
To get the dataset to A, run this from your laptop. It copies F to A through the laptop, so **[rev]** it uses your
laptop's connection; check the size first with `du -sh ~/sim_out/lerobot_sim_stage1` on F.
```bash
scp -3 -r <GPU F>:sim_out/lerobot_sim_stage1 <GPU A>:
```
On A, set `SIM_DATASET=~/lerobot_sim_stage1` when you run `pipeline.sh`.

- **[rev] Open issue, check before run 2+sim:** since PR #7 the real dataset's `front` view (cam1) is cropped to
  the table (`config/cameras.json`). The sim writer (`sim/twin/lerobot_writer.py`, `write_dataset.py`) doesn't
  apply that crop, so sim and real `front` images differ. Ask Yubo's agent to fix this before mixing them.

If F later trains run 2+sim, set up GR00T there too. First, on F, do the A0 `team_key.json` copy, the A2 secrets
steps and the A4 gcloud steps. **[rev]** Use a fresh shell, or `deactivate` the Isaac venv first: pipeline.sh uses
the active venv's python.
```bash
bash scripts/setup_brev.sh --only base,repo,groot --persist-env
```
- **[rev] Open issue:** F has no Flora, so pipeline.sh on F skips step 3, and Flora drops no episodes. Run 2+sim on
  F then isn't trained on the same real episodes as run 2 on A. Decide before comparing them at 10:30.
