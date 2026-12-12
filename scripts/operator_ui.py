"""Launch the UR12e_2 Switchgear Kitting Operator Console (Workstream D).

    python scripts/operator_ui.py --dry-run                             # offline demo & testing (default)
    python scripts/operator_ui.py --live                                # connect to UR12e_2 from .env
    python scripts/operator_ui.py --live --cosmos-url http://brev:8000  # live cell + Cosmos Reason 2

Runs on http://127.0.0.1:8080 by default (no extra web frameworks needed; Python stdlib only).
Press Ctrl-C to stop cleanly (triggers E-STOP on live cell before exiting).
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forgis.inspector import CosmosReason2Inspector, MockInspector  # noqa: E402
from forgis.orchestrator import DryRunPolicyRunner, KittingOrchestrator, LiveCellPolicyRunner  # noqa: E402
from forgis.ui import start_server  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="run offline with simulated arm & cameras (default)")
    mode.add_argument("--live", action="store_true", help="connect to UR12e_2 VLA runner via forgis.cell (.env)")
    mode.add_argument("--fallback", action="store_true", help="connect to UR12e_2 scripted top-down fallback picker")
    ap.add_argument("--host", default="127.0.0.1", help="HTTP bind address (default 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8080, help="HTTP port (default 8080)")
    ap.add_argument("--instruction", default="2 blue, 2 black, 1 beige", help="initial kitting instruction")
    ap.add_argument("--min-confidence", type=float, default=0.85, help="recall-biased intact confidence gate")
    ap.add_argument("--cosmos-url", default="", help="OpenAI-compatible Cosmos Reason 2 base URL")
    ap.add_argument("--cosmos-model", default="nvidia/Cosmos-Reason2-8B", help="Cosmos Reason 2 model name")
    ap.add_argument("--groot-host", default="", help="GR00T N1.7 ZMQ server host (uses forgis.groot_client)")
    ap.add_argument("--groot-port", type=int, default=5555, help="GR00T N1.7 ZMQ server port (default 5555)")
    ap.add_argument("--groot-token", default="", help="optional GR00T server --api-token")
    ap.add_argument("--groot-jpeg", type=int, default=90, help="JPEG quality for GR00T transport (0 = raw, default 90)")
    ap.add_argument("--no-parallel-cams", action="store_true", help="fetch cam1/cam2 sequentially on one Cell handle")
    ap.add_argument("--step-delay", type=float, default=0.4, help="dry-run simulated step duration (s)")
    args = ap.parse_args(argv)

    if args.live or args.fallback:
        from forgis.cell import connect
        from forgis.fallback_pick import FallbackPolicyRunner

        cell = connect(timeout_s=5.0)
        if args.fallback:
            runner = FallbackPolicyRunner(cell=cell)
        else:
            policy_fn = None
            if args.groot_host:
                from forgis.groot_client import GrootPolicy

                # LiveCellPolicyRunner maps 0..1 gripper -> metres via open/closed_m, so keep open_m=None here.
                token = args.groot_token or os.environ.get("GROOT_API_TOKEN") or None
                kwargs = {
                    "host": args.groot_host,
                    "port": args.groot_port,
                    "api_token": token,
                }
                if args.groot_jpeg > 0:
                    kwargs["jpeg_quality"] = args.groot_jpeg
                policy_fn = GrootPolicy(**kwargs)
            cam_cells = (
                None
                if args.no_parallel_cams
                else {"cam1": connect(timeout_s=3.0), "cam2": connect(timeout_s=3.0)}
            )
            runner = LiveCellPolicyRunner(cell=cell, policy_fn=policy_fn, cam_cells=cam_cells)
        inspector = (
            CosmosReason2Inspector(endpoint_url=args.cosmos_url, model=args.cosmos_model)
            if args.cosmos_url
            else CosmosReason2Inspector(model=args.cosmos_model)
        )
        label = "LIVE UR12e_2 (FALLBACK)" if args.fallback else "LIVE UR12e_2 (VLA)"
    else:
        runner = DryRunPolicyRunner(step_delay_s=args.step_delay)
        inspector = (
            CosmosReason2Inspector(endpoint_url=args.cosmos_url, model=args.cosmos_model)
            if args.cosmos_url
            else MockInspector(delay_s=args.step_delay)
        )
        label = "DRY-RUN"

    orch = KittingOrchestrator(
        runner=runner,
        inspector=inspector,
        instruction=args.instruction,
        min_confidence=args.min_confidence,
    )
    server, _ = start_server(orch, host=args.host, port=args.port)
    actual_port = server.server_address[1]
    print(f"Operator Console ({label}) listening at http://{args.host}:{actual_port}")
    print("Press Ctrl-C to stop (triggers E-STOP on exit).")
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\nShutting down: triggering E-STOP...")
        orch.emergency_stop()
        server.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
