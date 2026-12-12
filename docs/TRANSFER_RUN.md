# Cosmos Transfer 2.5: timing test, the 22:00 decision, the overnight run

This runbook times NVIDIA Cosmos-Transfer2.5 (2B, distilled edge model) on our own clips. At 22:00 it tells us
whether Transfer goes into run 2 or stays "explored" (PLAN.md 7.3 and 9.1).

- **Code:** branch `yubo/transfer-hook` (5 commits on main at `791bd79`, head `eb2fe89`). It only adds files, so it
  merges cleanly into any branch (checked against main `cbbe4cd` and `yubo/brev-setup`).
- **Time:** the install takes about 20-30 min and the timing test about 15 min. Both can run in the background
  in tmux.

Lines starting with `#` are notes, not commands. Times are Swiss local time. Never paste tokens into commands, chat
or the repo.

**[v2]** marks what the second verification pass (12 Dec, ~15:30) changed. It re-checked every upstream fact against
the repo at `2ff49d0` and the model pages. It also re-ran and extended the tests (15 pass on main `cbbe4cd`, with the
640x480 converter and the cam1 crop). Still nothing has run on a GPU. The code fixes are in commit `eb2fe89`:
- **[v2]** The bench now gets Cosmos's own per-chunk time. Upstream prints "Average time per chunk" and the
  video-guardrail blocks only to `<out>/debug.log`, not to the console, and the hook used to read only the console.
- **[v2]** A crash that repeats before any video now stops after 2 rounds. Before, it reloaded the model once per
  clip, which could cost hours.
- **[v2]** A run with nothing new to generate (all cached, GPU busy, `TRANSFER_MAX_CHUNKS=0`) used to end "failed".
- **[v2]** `TRANSFER_MAX_CHUNKS=0` rebuilds the Transfer dataset from the clip cache with no Cosmos install. That is
  how run 2 gets it now (§7): built against run 2's own fresh dataset, so the cam1 crop and the frame size always
  match. Cached clips are rescaled if the converter's frame size changed.
- **[v2]** `setup_transfer.sh`: its glibc check failed at random (about half the runs here) and made the script end
  with `[ERR]`. It now also pre-downloads the video guardrail's SigLIP model (3.5 GB).

---

## 0. Before you start

1. **The branch is on GitHub** as `yubo/transfer-hook`; once it's merged, main has these files.
2. **Accept the licences on Hugging Face.** Log in to the account whose token is in `HF_TOKEN` on the box. Then
   click "Agree" on each of these pages. They are auto-approved (**[v2]** checked: `"gated": "auto"` in the HF API),
   so each takes a second:
   - https://huggingface.co/nvidia/Cosmos-Transfer2.5-2B
   - https://huggingface.co/nvidia/Cosmos-Predict2.5-2B (its `tokenizer.pth` is the video VAE)
   - https://huggingface.co/nvidia/Cosmos-Guardrail1 (the guardrails are on by default; see §8)
3. **[v2] Which GPU.** PLAN.md 7.3 gives the timing test and the overnight run to **B**. If there are only two
   instances (A and F), the timing test runs on **A**, before Flora and before any training.
   - The GPU must not be training, serving GR00T for the arm, or running Flora. Transfer needs 65.4 GB of the 96 GB,
     and the bench refuses to start if less than that is free.
   - The GR00T test server (~8 GB) can stay up.
4. **Disk.** Transfer adds about 55 GB: the venv ~15 GB, weights ~34 GB, and the clips.
   - **[v2]** On A this comes on top of Flora (~186 GB, or ~56 GB Rewarder-only), GR00T, the episodes and 3
     checkpoints per run (10-20 GB each).
   - **[v2]** On a 300 GB A, install Transfer only if `df -h "$DATA_ROOT"` shows more than ~120 GB free after Flora's
     download. Otherwise use B.

## 1. Get the code (on the Transfer GPU, in tmux)

```bash
ssh -A <GPU>
tmux attach -t a || tmux new -s a
cd ~/forgis-hack && git fetch origin
# whatever branch you are on (main or yubo/brev-setup), add the Transfer files on top:
git checkout origin/yubo/transfer-hook -- scripts/transfer_hook.py scripts/transfer_hook.sh scripts/transfer_bench.sh \
  scripts/setup_transfer.sh config/transfer tests/stub_cosmos.py tests/test_transfer_hook.py
.venv/bin/python -m pytest -q tests/test_transfer_hook.py    # [v2] 15 passed, ~1 min; no GPU used (a stub stands in for Cosmos)
```
- **[v2]** Those files are now staged on your branch. Before a later `git pull` or `git checkout main`, unstage and
  remove them: `git rm -rq --cached -- scripts/transfer_hook.py scripts/transfer_hook.sh scripts/transfer_bench.sh scripts/setup_transfer.sh config/transfer tests/stub_cosmos.py tests/test_transfer_hook.py`.
  Then delete the same paths with `rm -r`. Once the branch is merged, main has them anyway.

## 2. Install Cosmos Transfer (about 20-30 min, safe to rerun)

```bash
cd ~/forgis-hack
echo "$DATA_ROOT"                     # must be the big disk (set by setup_brev.sh --persist-env); else: export DATA_ROOT=<big disk>
[ -n "$HF_TOKEN" ] && echo token set  # from ~/.config/forgis/secrets.env (quickstart A2)
bash scripts/setup_transfer.sh --dry-run          # optional: prints what it would do, changes nothing
bash scripts/setup_transfer.sh 2>&1 | tee "$DATA_ROOT/setup_transfer.log"
. "$DATA_ROOT/transfer_env.sh"                    # COSMOS_DIR, HF_HOME, PATH; add this line to ~/.bashrc too
```

The script does the following:
- Checks the GPU, the driver, glibc and the disk.
- Installs `git-lfs`, `ffmpeg`, `libx11-dev` and uv if any is missing.
- Clones `nvidia-cosmos/cosmos-transfer2.5` into `$DATA_ROOT/cosmos-transfer2.5` at commit `2ff49d0`, which is
  upstream's `main` today. The hook's flags were checked against that commit.
- Runs `uv python install && uv sync --extra=cu128`.
- Checks that torch has kernels for this GPU (sm_120) and that the CLI offers `edge/distilled`.
- Checks your Hugging Face access to the three repos above.
- Pre-downloads about 34 GB of weights into `$HF_HOME`, so the timed run does not download. These are the distilled
  edge model, the Reason1-7B text encoder, the VAE, the guardrails and Qwen3Guard, plus **[v2]** SigLIP.

**It must end with `[OK] Cosmos Transfer ready`.** If it prints `[ERR]`, see §9. Optional end-to-end proof
(one real 93-frame generation on a test pattern, ~3-5 min):
```bash
bash scripts/setup_transfer.sh --check --smoke    # [OK] smoke: .../transfer_smoke/out/smoke.mp4 in N s
```
- **[v2]** Do run the smoke test if `nvidia-smi` shows a driver older than 580. Torch's kernels are checked, but
  flash-attn and transformer-engine for this GPU only show up in a real generation.

## 3. A dataset to time on

Use a converted LeRobot dataset with cam2 videos. Either of these works:
```bash
ls "$DATA_ROOT/work/dataset/meta/info.json"       # exists once pipeline.sh has run (even the SKIP="3 6" plumbing run)
# or convert a few episodes yourself (the same flags pipeline.sh uses):
.venv/bin/python scripts/mcap_to_lerobot.py <episodes folder> --out "$DATA_ROOT/transfer_bench_ds" --flip cam1
```
- **[v2]** On main since PR #8, the converter writes every camera at 640x480 (earlier: 1024x768) and crops cam1. The
  hook reads the size and the crop from the dataset, so both work.

## 4. The timing test

```bash
cd ~/forgis-hack && . "$DATA_ROOT/transfer_env.sh"
nvidia-smi --query-gpu=memory.used,memory.total --format=csv      # must show < ~30 GB used
# 1 clip first (~3-6 min: model load + one 93-frame chunk); it shows the install works on our data
bash scripts/transfer_bench.sh "$DATA_ROOT/work" --n 1
# then the real number: 5 clips in one run (one model load), ~10-15 min
bash scripts/transfer_bench.sh "$DATA_ROOT/work" --n 5 --plan-episodes 300
```
- `--plan-episodes 300` projects the run to the 23:15 cutoff (≥ 150 cycles, 2 dataset episodes per cycle). Use
  the count you expect.
- Each run writes `$DATA_ROOT/transfer_bench/<date-time>/`. The last lines printed are the decision paragraph.

## 5. What the output means

| File | Meaning |
|---|---|
| `decision.txt` | One paragraph, for example: "At 95.0 s per 93-frame chunk (start-up 120 s, 1 GPU, ...), all 968 cam2 chunks ... would take 25.6 h (3.2 chunks per episode). For 300 episodes at the cutoff ... 50 chunks take 1.35 h; a 3 h window fits 112 chunks (~35 whole episodes ...). Verdict on timing alone: GO with TRANSFER_MAX_CHUNKS=112" |
| `bench.json` `s_per_chunk` | Seconds per 93-frame chunk, end to end, with the model already loaded. That covers text encoding, edges, diffusion, VAE, guardrails and saving. `s_per_chunk_method` says how it was measured. **[v2]** With `--n 1` it is Cosmos's own "Average time per chunk" (edges + diffusion + VAE decode only), read from Cosmos's `debug.log`, which is optimistic. Use `--n 5` |
| `bench.json` `startup_s` | One-time model load per Cosmos run |
| `bench.json` `gpu` | Per GPU: `baseline_mib` (already used before the run), `peak_mib`, `peak_minus_baseline_mib` (Transfer's own footprint) |
| `bench.json` `per_clip` | Each clip: `gen_s` (Cosmos's own time), `wall_s` (time between outputs), `state`, `error` |
| `preview/*_input_vs_transfer.mp4` | The input on the left and the Transfer output on the right. **Look at 2-3 of them** (see §6) |
| `dataset/` | The augmented episodes in our LeRobot layout: same rows and actions, and `"synthetic": true` in `meta/episodes.jsonl`. This proves the output loads like our data |
| `work/cosmos_a1_g0.log` | Cosmos's console output: progress, crashes |
| **[v2]** `work/out_a1_g0/debug.log` | Cosmos's full log: per-chunk times, guardrail blocks, everything the console hides |

Copy the previews to your laptop:
`scp -r <GPU>:<DATA_ROOT on it>/transfer_bench/<date-time>/preview .`

The public figure is 78.5 s per chunk on an RTX PRO 6000 Blackwell **Server Edition**, but that is the diffusion
part only (docs/inference.md, "Avg. Distilled Model Diffusion Time"). Expect `s_per_chunk` to be higher.
**[v2]** Brev's RTX PRO 6000 may be another edition.

## 6. Decision rule at 22:00

Take `S = s_per_chunk` and `U = startup_s` from the `--n 5` bench.

- **Window W:** the hours a GPU other than A's training/serving GPU is free overnight.
  - About **3 h on B** (cutoff dataset ready ~00:00, cache copied to A by 03:15).
  - About **2.25 h on F** if there are only 2 instances and F is idle (stop by 02:15; F serves run 1 from ~02:30).
  - For another W (or episode count), recompute the paragraph from the bench without the GPU:
    `cd ~/forgis-hack && .venv/bin/python -c "import json,sys; sys.path.insert(0,'scripts'); import transfer_hook as t; print(t.decision(json.load(open(sys.argv[1])), 2.25, 50, 300))" <bench folder>/bench.json`
    (arguments: hours, target chunks, episodes at the cutoff). Or use the formula below.
- **Chunks that fit:** `fit = floor((W x 3600 - U) / S)`. With U ≈ 2 min and W = 3 h:

  | S (s/chunk) | 79 | 100 | 120 | 150 | 200 | > 213 |
  |---|---|---|---|---|---|---|
  | fit in 3 h | 135 | 106 | 89 | 71 | 53 | < 50 |

**GO (Transfer goes into run 2)** only if all three hold:
1. `fit >= 50` (the plan's ~50 chosen cam2 chunks: beige blocks first, harsh-lighting scenes included).
2. **The previews pass:**
   - the gripper, bins and every block stay in place with the same shape;
   - **each block keeps its colour** (blue, black, beige);
   - the lighting or bench top did change;
   - no flicker or garbage.

   This check matters because edge control keeps outlines, not colours. The Cosmos Cookbook uses edge-only
   control precisely to change colours and textures. A recoloured block under a colour-conditioned prompt
   ("... the blue terminal block") teaches the wrong thing.
3. A spare GPU exists for the window: B, or F as above. Transfer never runs on A during run 1, or on the serving
   GPU.

Then set `TRANSFER_MAX_CHUNKS = fit` and `TRANSFER_TIMEOUT_S` = the seconds left before 03:00. The timeout keeps
whatever is done. Follow §7.

**NO-GO**, if any of the three fails: Transfer is "explored". Keep the bench folder (`bench.json`, `decision.txt`,
previews) as the evidence for PIPELINE.md, then stop. Write the PIPELINE.md row like this:
- **Cosmos Transfer:** timed N clips, S s/chunk, fit X in the night window.
- **In the served checkpoint?** No (explored).
- **Evidence:** `bench.json` and commit `yubo/transfer-hook`.

If the timing alone fails but the previews look good, one untested speed-up is worth one more bench:
`--resolution 480`, which generates at 640x480 instead of 960x704. **[v2]** Our data is now 640x480, so at "720"
Cosmos upscales it first and "480" is its native size. Its quality with the distilled model, which was trained at
720p, is unknown: check the previews again. If you use it, set `TRANSFER_RESOLUTION=480` for every later step too,
including §7 on A, because the cache is keyed by it.

## 7. If GO: the overnight run (on B; same commands on F)

Set up B once: quickstart A1/A2, `bash scripts/setup_brev.sh --only base,repo --persist-env`, then §1-§2 of this
file. B needs `HF_TOKEN`, but no `team_key.json`.

**~23:45, after run 1 on A has converted the cutoff data.** On A, `$DATA_ROOT/work/dataset/meta/info.json` exists
and `pipeline_status.json` shows step 6 running. From your laptop, copy A to B through the laptop:
```bash
ssh <GPU B> 'mkdir -p transfer_work && rm -rf transfer_work/dataset'
scp -3 -r <GPU A>:<DATA_ROOT on A>/work/dataset <GPU B>:transfer_work/
```
This dataset already leaves out Flora's drops and the held-out episodes, because it is the one run 1 trains on.

**On B, in tmux:**
```bash
cd ~/forgis-hack && . "$DATA_ROOT/transfer_env.sh"
export TRANSFER_DATASET=~/transfer_work/transfer TRANSFER_MAX_CHUNKS=<fit> TRANSFER_TIMEOUT_S=<seconds until 03:00>
bash scripts/transfer_hook.sh ~/transfer_work --dry-run | tail -3     # optional: shows windows and the command
bash scripts/transfer_hook.sh ~/transfer_work 2>&1 | tee ~/transfer_work/transfer.log
# ends with: transfer: <E> synthetic episodes (<F> frames) in /home/.../transfer_work/transfer; <k> new clips ok, ...
```
- It prints `transfer: i/N clips back` as it goes.
- Ctrl-C, or the timeout, stops Cosmos and keeps what finished.
- A rerun reuses everything already generated (cache in `~/transfer_work/transfer_cache`). Only new windows cost
  time.
- **[v2]** Look at 2-3 clips of `~/transfer_work/transfer/videos/chunk-000/observation.images.cam2/` before you copy
  anything. They are the first real outputs of the night.

**[v2] 03:00-03:15, from your laptop, copy the clip cache (not the dataset) to A:**
```bash
scp -3 -r <GPU B>:transfer_work/transfer_cache <GPU A>:<DATA_ROOT on A>/work/
```

**[v2] 03:30, run 2 on A.** A has no Cosmos, and doesn't need it. With `TRANSFER_MAX_CHUNKS=0`, pipeline.sh step 4
rebuilds `work/transfer` from the cache against run 2's own freshly converted `work/dataset`. That takes a few
minutes of CPU and no GPU.
```bash
cd ~/forgis-hack
export TRANSFER_CMD="$PWD/scripts/transfer_hook.sh" TRANSFER_DATASET="$DATA_ROOT/work/transfer" TRANSFER_MAX_CHUNKS=0
# plus any non-default TRANSFER_* you used on B (e.g. TRANSFER_RESOLUTION=480, TRANSFER_CAMERAS): the cache is keyed by them
NO_CAPTIONS=1 bash scripts/pipeline.sh "$DATA_ROOT/work" --experiment-name run2 2>&1 | tee "$DATA_ROOT/run2.log"
grep -A4 '"transfer"' "$DATA_ROOT/work/pipeline_status.json"   # "state": "done", "episodes": <E> (as on B)
grep '"datasets"' "$DATA_ROOT/work/pipeline_status.json"       # .../work/dataset:.../work/transfer
```
- If `"episodes"` is 0 or far below B's count, the cache missed. Usually a `TRANSFER_*` setting differs from B's, or
  the cache landed in the wrong folder (it must be `$DATA_ROOT/work/transfer_cache`). Run 2 then trains on real
  data only, which is safe.
- Fallback, the old way: copy B's `transfer_work/transfer` to A's `$DATA_ROOT/work/` and run without
  `TRANSFER_CMD`. That only works if nobody changed the converter on A between 23:15 and 03:30. The Transfer
  dataset's cam1 and frame size come from the 23:15 conversion.

**Optional early start (more chunks).** At ~22:15, give B a dataset of what has been recorded so far and run the
hook with a timeout to ~23:45. Then, after the cutoff, replace `transfer_work/dataset` with the cutoff dataset and
run again.
- Clips are cached by episode name and start frame, not by dataset index, so windows already generated are reused
  even though the dataset was rebuilt.
- To make the early dataset on A, convert directly with pipeline.sh's own flags. This needs no GPU and doesn't
  disturb Flora:
  `.venv/bin/python scripts/mcap_to_lerobot.py "$DATA_ROOT/work/episodes" --flip cam1 --skill-logs "$DATA_ROOT/work/skills" --exclude "$DATA_ROOT/work/exclude.txt" --out "$DATA_ROOT/transfer_early/dataset"`
  Then copy `transfer_early/dataset` to B's `transfer_work/` as above.
- Caveat: episodes Flora drops later still get Transfer clips here, which costs time but does no harm. The final
  run only uses windows of the cutoff dataset.

**Inside pipeline.sh instead (only if a free GPU is the same box that runs the pipeline):**
`TRANSFER_CMD=$PWD/scripts/transfer_hook.sh TRANSFER_DATASET=<work>/transfer bash scripts/pipeline.sh <work>`.
- If Transfer fails, the hook exits 0 and training goes on without it. The reason is in `pipeline_status.json`
  under `"transfer"`.

## 8. Settings worth knowing (env vars)

| Variable | Default | Meaning |
|---|---|---|
| `TRANSFER_MAX_CHUNKS` | 50 | Cosmos generations per run; `all`; `0` = only what's in the cache. **[v2]** `0` needs no Cosmos install and no GPU |
| `TRANSFER_CAMERAS` | cam2 | `cam1,cam2` doubles the cost (cam1 is already upright and cropped in the dataset) |
| `TRANSFER_PRIORITY` | beige\|grey\|gray | regex on the episode's task text; matches go first |
| `TRANSFER_TIMEOUT_S` | none | hard stop; finished clips are kept |
| `TRANSFER_GPUS` | 1 | N GPUs on one box = N independent Cosmos processes |
| `TRANSFER_GUARDRAILS` | 1 | see below |
| `TRANSFER_RESOLUTION` | 720 | **[v2]** `480` = 640x480, untested (§6) |
| `TRANSFER_COSMOS_ARGS` | none | extra upstream flags, e.g. `--compile-tokenizer MODERATE` (upper case, or upstream rejects it) |
| `TRANSFER_PROMPTS` | `config/transfer/prompts.json` | the 6 scenes: harsh sun, cold fluorescent, dim lamp, overhead spot, overcast, warm tungsten |

**Guardrails stay on.**
- The NVIDIA Open Model License (2025-10-24, §2.1) ends your rights if you disable a safety guardrail without a
  substantially similar replacement. `TRANSFER_GUARDRAILS=0` exists, but it is a human decision, not a speed knob.
- What the guardrails do: they check the prompt (a blocklist and Qwen3Guard), check the output video (SigLIP-based
  filter) and blur faces (RetinaFace). A blocked clip is skipped and the batch goes on.
- If Transfer output trains the served model, the same licence asks for a **"Built on NVIDIA Cosmos"**
  attribution. Put it in PIPELINE.md.

## 9. Troubleshooting

| Symptom | Fix |
|---|---|
| `no access to nvidia/...` / `GatedRepoError` / 401 / 403 | §0 step 2 with the same HF account as the token; `uvx hf auth whoami` |
| `invalid choice: 'edge/distilled'` (manual runs) | `export COSMOS_EXPERIMENTAL_CHECKPOINTS=1` (the hook sets it; upstream's docs forget it) |
| `less than 65.4 GB free` | something else is on the GPU (`nvidia-smi`); stop it or use another GPU. `--force` only if you know it fits |
| setup: `this torch has no kernels for sm_120` / `no kernel image is available` | `COSMOS_CUDA=cu130 bash scripts/setup_transfer.sh` (needs a CUDA 13 driver, ≥ 580), or upstream's Blackwell container `docker/nightly.Dockerfile` |
| `driver ... < 570.124.06` | pick a Brev image with a newer driver |
| **[v2]** setup: `[ERR] glibc 2.3x ... 0 < 2.35` on Ubuntu ≥ 22.04 | the old script's flaky check; you have the old file. Redo the `git checkout origin/yubo/transfer-hook -- ...` of §1 |
| `uvx: command not found` in the Cosmos log | `. "$DATA_ROOT/transfer_env.sh"` (puts `~/.local/bin` on PATH) |
| bench: `No clip came back` | read `work/cosmos_a1_g0.log` in the bench folder (last 50 lines), then **[v2]** `work/out_a1_g0/debug.log` |
| **[v2]** `Cosmos crashed in 2 rounds in a row without writing any video` | it dies on every clip: the end of `cosmos_a1_g0.log` says why (often CUDA kernels, see the sm_120 row) |
| some clips `guardrail blocked it` | a few are OK; **[v2]** the reason is in `out_a<N>_g<M>/debug.log` (search `GUARDRAIL BLOCKED`), not in the console log |
| `No space left on device` | `DATA_ROOT`/`HF_HOME` must be on the big disk |

## 10. Upstream facts this relies on

**[v2] Re-checked independently** on 12 Dec against https://github.com/nvidia-cosmos/cosmos-transfer2.5 at
`2ff49d0` (= upstream `main` today), the Hugging Face API and model pages, and the licence page. All of these are
**confirmed**:
- **Install:** `uv python install && uv sync --extra=cu128`, or `--extra cu130`. Requirements: Linux x86-64,
  glibc ≥ 2.35, driver ≥ 570.124.06 (CUDA 12.8.1), Ampere or newer. Blackwell Docker: `docker/nightly.Dockerfile`.
  ([setup.md](https://github.com/nvidia-cosmos/cosmos-transfer2.5/blob/2ff49d0/docs/setup.md))
  The cu128 extra pins torch 2.7.0, flash-attn 2.7.3 and transformer-engine 2.2.0; cu130 pins torch 2.9.1
  (`packages/cosmos-oss/pyproject.toml`).
- **VRAM:** 65.4 GB. ([inference.md](https://github.com/nvidia-cosmos/cosmos-transfer2.5/blob/2ff49d0/docs/inference.md),
  [model card](https://huggingface.co/nvidia/Cosmos-Transfer2.5-2B))
- **Distilled model** ([inference.md](https://github.com/nvidia-cosmos/cosmos-transfer2.5/blob/2ff49d0/docs/inference.md)):
  - run it with `--model=edge/distilled` and `num_steps: 4`;
  - "strictly 93 sampled frames";
  - 78.5 s average diffusion time per chunk on 1 RTX PRO 6000 Blackwell SE (33.7 s on 4 GPUs, 25.0 s on 8);
  - the base edge model takes 605.7 s on 1 GPU;
  - multi-GPU runs use `torchrun --nproc_per_node=N`. The hook instead runs N independent processes, which gives
    more chunks per hour.
- **`COSMOS_EXPERIMENTAL_CHECKPOINTS=1` is required** for `edge/distilled`. Without it, `cosmos_transfer2/config.py`
  doesn't register the checkpoint (`41f07f13-...`) or the CLI choice. Upstream's `tests/docs_test/distilled_edge.sh`
  sets it, and docs/inference.md doesn't mention it.
- **CLI** (`examples/inference.py`, tyro): `-i <jsonl> -o <dir> --model=edge/distilled`, plus
  `--disable-guardrails`, `--offload-guardrail-models` and `--compile-tokenizer {NONE,MODERATE,AGGRESSIVE}`.
  **[v2]** The upper case was confirmed with the pinned tyro 0.9.35 on a copy of upstream's field definitions.
- **Spec JSON** (`InferenceArguments`, `extra="forbid"`): the hook's keys `name`, `prompt`, `video_path`, `seed`,
  `resolution` (a string), `num_steps`, `edge.{control_weight, preset_edge_threshold}` and `guidance` are all
  fields. Any unknown key makes the whole file fail validation.
- **Batches:** `keep_going` defaults to true and only skips guardrail blocks. Any exception ends the whole batch
  (`Control2WorldInference.generate`).
- **Distilled specifics:** guidance and the negative prompt are ignored, because CFG is distilled in.
- **Video handling** (`transfer2/inference/inference_pipeline.py`, `utils.py`):
  - frames are read as they are, with no fps resampling;
  - a clip shorter than 93 frames is reflect-padded, then trimmed back, so the output has as many frames as the
    input;
  - the output is resized back to the input size (`keep_input_resolution`, default true);
  - a 4:3 input runs at 960x704 at "720" and 640x480 at "480".
- **Controls:** edge, vis (blur), depth and seg. Only edge has a distilled checkpoint.
- **[v2] Logging:** `cosmos_oss/init.py` hides every `cosmos_transfer2._src.*` message from the console. "Average time
  per chunk" and the video guardrail's "GUARDRAIL BLOCKED" are only in `<out>/debug.log`. "Processing sample" and
  the prompt-guardrail block do reach the console.
- **Weights** (sizes from the HF API):
  - distilled edge, 4.72 GB;
  - Cosmos-Reason1-7B text encoder, 16.6 GB (not gated);
  - Wan2.1 VAE (`Cosmos-Predict2.5-2B/tokenizer.pth`), 0.51 GB;
  - Guardrail1, 7.2 GB;
  - Qwen3Guard-Gen-0.6B, 1.5 GB;
  - **[v2]** `google/siglip-so400m-patch14-384`, 3.5 GB, used by the video guardrail; the old setup didn't fetch it.

  Transfer2.5-2B, Predict2.5-2B and Guardrail1 are gated with `"gated": "auto"`.
- **Licence:** [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license),
  last modified 24 Oct 2025.
  - The guardrail clause is in §2.1, "Conditions for Use".
  - The "Built on NVIDIA Cosmos" duty, in the Redistribution section, also covers using outputs "to create, train,
    fine tune, or otherwise improve an AI model".
  - The code is Apache-2.0.
- **Repo status:** the README says it is no longer under active development and points to Cosmos 3.
- **[v2] GR00T side** ([Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T) `launch_finetune.py`,
  `lerobot_episode_loader.py`):
  - `--dataset-path` is split on `:`, so pipeline.sh's `dataset:transfer` mix works;
  - each dataset needs its own `meta/stats.json`, which pipeline.sh makes;
  - videos are decoded by frame index, so the hook's exact frame counts matter;
  - tasks come from each dataset's own `tasks.jsonl`, which the hook copies.

**Not confirmed:** the bench measures some of these, the previews show others.
- The end-to-end seconds per chunk on our 640x480 (since PR #8), 15 fps clips with the guardrails on, and the model
  start-up time. The distilled checkpoint's metadata says it was trained at 720p, 16 fps.
- Whether the cu128 venv (torch 2.7.0, flash-attn 2.7.3, transformer-engine 2.2.0) runs on the RTX PRO 6000 in a
  plain venv. Upstream's Docker route for Blackwell is `nightly.Dockerfile`. `setup_transfer.sh` checks torch;
  `--smoke` checks the rest.
- The distilled model's own peak memory.
- Quality: whether edge-only keeps block colours, and how `--resolution 480` and `sigma_max` behave with the
  distilled model.
- How often the guardrails block our robot footage.
- Whether the pre-download covers every file the first run fetches. **[v2]** The code shows no other download
  beyond SigLIP.
- NVIDIA's "~1 h for 300 x 20 s" figure. Public numbers say ~21 h of diffusion alone at 15 fps (968 chunks x
  78.5 s), ~26 h counting partial windows.
