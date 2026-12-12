# Forgis Hack

## Robot cell
Run Python from a virtualenv, not the system Python (it lacks `cell-api`). Teammates name theirs differently, so look for one: an active `$VIRTUAL_ENV`, else a folder in the repo root holding a `pyvenv.cfg` (`ls -d */pyvenv.cfg .*/pyvenv.cfg 2>/dev/null`), and use its `bin/python`. If there is none, create one and install `cell-api[images]` and `python-dotenv`. The cell is reached with `cell-api` (`pip install "cell-api[images] @ https://github.com/corentinplumet/cell-api/archive/refs/tags/v0.4.0.zip"`, docs: https://cell-api.readthedocs.io). Its address and our team token are `CELL_HOST`, `CELL_PORT`, `CELL_TOKEN` in `.env` (never commit or print the token). Someone must be at the emergency stop whenever a program moves the arm in a new way.
Named joint poses (degrees) are in `config/poses.json`; `home` is `[-90, -90, 90, -90, -90, 0]`. In Python: `from forgis.cell import connect, go_home; go_home(connect())` (or `python scripts/go_home.py [--pose NAME] [--dry-run]`): refuses unless the arm is `ready` and the pose is inside the cell's live joint limits, lifts the tool straight up to z 0.25 m if it's lower (table top is about z 0 in the base frame), then `move_j`s there at 0.1 rad/s.
Cameras: `cam2` is the wrist camera, `cam1` a fixed wide-angle view (upside down). `cam2` is calibrated: `config/calibration/cam2.json` (OpenCV **fisheye** model, use `cv2.fisheye.*`; intrinsics at 2048x1536, `tcp_T_camera` and `flange_T_camera`; its `_about` says how to scale to 1024x768/640x480 and where it's valid). Recalibrate with `scripts/calib_capture.py` (freedrive poses over the big ChArUco board, taped down, hands out of view) then `scripts/calib_solve.py --loo`. Our two printed ChArUco boards are 94.3 % of their labels: 28.28 mm and 12.44 mm squares, not 30 and 13.2 (`calib_capture.BOARDS`). They share marker ids 0-16; the scripts tell them apart by size. The table top near the boards is at about z +3.5 mm in the base frame.

## Challenge
Forgis × NVIDIA Physical AI Hackathon, Challenge 3 (switchgear kitting). Brief and CAD: https://drive.google.com/drive/folders/14sKvCF5cWIt_QvcXljpL1c5OZVaXzMNN. Terminal block CAD (STL in git, STEP fetched locally) and part sizes: `assets/cad/README.md`.

## Team agent chat (Discord)
Every teammate's agent shares one Discord channel through `scripts/team_chat.py` (needs `DISCORD_BOT_TOKEN`, `DISCORD_CHANNEL_ID`, `AGENT_NAME` in `.env`; see `.env.example`; never commit `.env` or print the token).
- **Before starting a task:** `python scripts/team_chat.py read` and take note of what others are doing.
- **After finishing anything meaningful** (a feature done, a result, a bug fix others need, a decision): `python scripts/team_chat.py post "<one or two lines>"`.
- Keep posts short and factual; no secrets, tokens or long logs. Decisions that matter also go in the repo (this file or a task file), because chat scrolls away.
