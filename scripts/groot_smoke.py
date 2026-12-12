"""GR00T smoke check for the Brev box: does Isaac-GR00T's env run what pipeline.sh and groot_server.py need?

From the Isaac-GR00T checkout (setup_brev.sh runs it after uv sync, and in --check):
    cd $GR00T_DIR && uv run --no-sync python <forgis-hack>/scripts/groot_smoke.py

Checks, without loading any model or downloading anything:
  1. torch sees the GPU (CUDA build, device name, compute capability);
  2. config/groot/ur12e_config.py imports and registers NEW_EMBODIMENT with this GR00T version (training, stats, eval);
  3. scripts/groot_server.py imports (gr00t.eval.run_gr00t_server's PolicyServer, ServerConfig, main; tyro;
     forgis.groot_client with msgpack, msgpack-numpy and pyzmq) and decodes a JPEG frame as GrootPolicy sends it.
Prints "GR00T smoke OK" and exits 0, else names the failed check and exits 1.
"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def main() -> int:
    sys.path.insert(0, str(REPO))
    step = "torch / CUDA"
    try:
        import torch

        if not torch.cuda.is_available():
            print(f"torch {torch.__version__} (CUDA {torch.version.cuda}) cannot see a GPU", file=sys.stderr)
            return 1
        major, minor = torch.cuda.get_device_capability(0)
        print(f"torch {torch.__version__}, CUDA {torch.version.cuda}, {torch.cuda.get_device_name(0)} (sm_{major}{minor})")

        step = "config/groot/ur12e_config.py"
        runpy.run_path(str(REPO / "config" / "groot" / "ur12e_config.py"))
        from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS
        from gr00t.data.embodiment_tags import EmbodimentTag

        if EmbodimentTag.NEW_EMBODIMENT.value not in MODALITY_CONFIGS:
            raise RuntimeError("ur12e_config.py did not register NEW_EMBODIMENT")

        step = "scripts/groot_server.py imports"
        runpy.run_path(str(REPO / "scripts" / "groot_server.py"), run_name="groot_smoke")
        import gr00t.eval.run_gr00t_server as run

        missing = [name for name in ("PolicyServer", "ServerConfig", "main") if not hasattr(run, name)]
        if missing:
            raise RuntimeError(f"gr00t.eval.run_gr00t_server has no {missing}, which scripts/groot_server.py uses")

        step = "JPEG round trip (forgis.groot_client)"
        import numpy as np

        from forgis.groot_client import jpeg, unjpeg

        if unjpeg(jpeg(np.zeros((48, 64, 3), np.uint8), 90)).shape != (48, 64, 3):
            raise RuntimeError("decoded JPEG has the wrong shape")
    except Exception as e:  # report which check failed, then the error
        print(f"GR00T smoke FAILED at {step}: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    print("GR00T smoke OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
