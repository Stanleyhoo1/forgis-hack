"""Launch the UR12e_2 Switchgear Kitting Operator Console (Workstream D, PLAN.md §2.2).

    python scripts/operator_ui.py --dry-run                                       # offline demo & tests (default)
    python scripts/operator_ui.py --live --stage1 scripted --stage2 scripted      # all-scripted fallback on UR12e_2
    python scripts/operator_ui.py --live --stage1 learned --stage2 scripted \\
        --groot-host <brev-ip> --groot-port 5555 --anomaly-model data/anomaly_model.json \\
        --cosmos-url http://<brev>:8000 --cosmos-ref-dir data/blocks  # learned S1 + anomaly + Cosmos 2-image explainer

Runs on http://127.0.0.1:8080 by default (zero extra web deps; Python stdlib only).
Press Ctrl-C to stop cleanly (triggers E-STOP on live cell before exiting).
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forgis.inspector import (  # noqa: E402
    AnomalyInspector,
    CompositeInspector,
    CosmosReason2Inspector,
    Inspector,
    MockInspector,
)
from forgis.orchestrator import (  # noqa: E402
    DEFAULT_FLIP_MODE,
    DEFAULT_RIM_WALL,
    VALID_FLIP_MODES,
    VALID_RIM_WALLS,
    VALID_STAGE_MODES,
    DataEngineRecorder,
    DryRunPolicyRunner,
    KittingOrchestrator,
    LiveCellPolicyRunner,
)
from forgis.ui import start_server  # noqa: E402


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="run offline with simulated arm & cameras (default)")
    mode.add_argument("--live", action="store_true", help="connect to UR12e_2 via forgis.cell (.env)")
    mode.add_argument("--fallback", action="store_true", help="alias for --live --stage1 scripted --stage2 scripted")

    ap.add_argument("--stage1", choices=VALID_STAGE_MODES, default="scripted", help="stage 1 mode (learned|scripted)")
    ap.add_argument("--stage2", choices=VALID_STAGE_MODES, default="scripted", help="stage 2 mode (learned|scripted)")
    ap.add_argument(
        "--flip-mode",
        choices=VALID_FLIP_MODES,
        default=DEFAULT_FLIP_MODE,
        help="flip method for closed-face blocks: rim (near-rim ledge flip back into bin, default) or tilt (staging pad)",
    )
    ap.add_argument(
        "--rim-wall",
        choices=VALID_RIM_WALLS,
        default=DEFAULT_RIM_WALL,
        help="source bin wall used when --flip-mode rim (near|east|west, default near)",
    )
    ap.add_argument("--color-agnostic-stage1", action="store_true", help="use colour-agnostic Stage-1 prompt")
    ap.add_argument("--stage1-timeout", type=float, default=90.0,
                    help="learned stage 1 time limit, s (default 90; wall time, or policy seconds with --stop-and-go; run 2's demos take 14-88 s, median 36)")
    ap.add_argument("--stage1-hover-misses", type=int, default=3,
                    help="hand learned stage 1 to scripted after this many checks at rest at hover height without the "
                         "named block under cam2: after each stop-and-go chunk in the band, or a streaming stop there "
                         "(streaming resumes ~0.2 s between checks, so 3 give it ~0.6 s in the band; 0: wait for "
                         "--stage1-timeout)")
    ap.add_argument("--stage1-min-tcp-z", type=float, default=0.085,
                    help="learned stage 1 hands to scripted instead of sending a chunk whose FK takes the TCP under "
                         "this z, m (default 0.085: run 2's hovers end at 0.08-0.16; 0: off)")
    ap.add_argument("--stage1-handover", choices=("hover", "pause"), default="hover",
                    help="learned stage 1 ends at a pause only at hover height with the named block centred in cam2 "
                         "(hover, default), or at its first pause (pause)")
    ap.add_argument("--host", default="127.0.0.1", help="HTTP bind address (default 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8080, help="HTTP port (default 8080)")
    ap.add_argument("--instruction", default="2 blue, 2 black, 1 beige", help="initial kitting instruction")
    ap.add_argument("--min-confidence", type=float, default=0.85, help="recall-biased intact confidence gate")
    ap.add_argument(
        "--anomaly-model",
        default="",
        help="path to fitted BlockAnomalyScorer JSON (from scripts/eval_inspector.py --save-anomaly)",
    )
    ap.add_argument("--cosmos-url", default="", help="OpenAI-compatible Cosmos Reason 2 URL (explainer by default)")
    ap.add_argument("--cosmos-model", default="nvidia/Cosmos-Reason2-8B", help="Cosmos Reason 2 model name")
    ap.add_argument(
        "--cosmos-ref-dir",
        default="",
        help="optional intact reference photo folder (or capture_blocks.py dir) for Cosmos 2-image ref-compare",
    )
    ap.add_argument("--cosmos-vote", action="store_true", help="allow Cosmos Reason reject vote (only after §5.3 gate)")
    ap.add_argument("--groot-host", default="", help="GR00T N1.7 ZMQ server host (uses forgis.groot_client)")
    ap.add_argument("--groot-port", type=int, default=5555, help="GR00T N1.7 ZMQ server port (default 5555)")
    ap.add_argument("--groot-token", default="", help="optional GR00T server token (defaults to GROOT_API_TOKEN)")
    ap.add_argument("--groot-jpeg", type=int, default=90, help="JPEG quality for GR00T transport (0 = raw, default 90)")
    ap.add_argument("--no-parallel-cams", action="store_true", help="fetch cam1/cam2 sequentially on one Cell handle")
    ap.add_argument(
        "--stop-and-go",
        action="store_true",
        help="learned stages hold still while the cameras are read, then run one whole chunk (for a slow camera link)",
    )
    ap.add_argument("--stop-and-go-steps", type=int, default=16, help="chunk steps run per stop-and-go cycle (default 16)")
    ap.add_argument(
        "--frame-server",
        default="",
        help="learned stages read both cameras from scripts/jetson_frame_server.py at this URL (e.g. "
        "http://192.168.252.41:5570; token: CELL_TOKEN) instead of cell.image()",
    )
    ap.add_argument("--dry-run-motions", action="store_true", help="log planned fallback motions without moving arm")
    ap.add_argument(
        "--staging-pad-height-m",
        type=float,
        default=None,
        help="staging flip pad height above table in m (default 0.0 flat orange pad; opt-in 0.22-0.24 for raised platform; overrides floor.json)",
    )
    ap.add_argument(
        "--pad-overhang-clear",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="enable/disable overhang edge release past a raised staging platform far edge (default False for flat pad)",
    )
    ap.add_argument(
        "--flip-tilt-deg",
        type=float,
        default=None,
        help="staging-pad flip tilt angle in deg [85..125] (default 105.0 flat pad, or floor.json staging_platform)",
    )
    ap.add_argument(
        "--staging-pad-xy",
        type=float,
        nargs=2,
        metavar=("X", "Y"),
        default=None,
        help="staging flip platform centre XY in UR12e base frame (m), e.g. --staging-pad-xy 0.561 0.343",
    )
    ap.add_argument(
        "--hover-only",
        action="store_true",
        help="run Stage 1 hover + inspection + image logging only (skip Stage 2 grasp/place)",
    )
    ap.add_argument(
        "--two-phase-close",
        action="store_true",
        help="enable opt-in two-phase force-limited close (Phase 1 w-20mm @ 60/50N -> +2 cm lift -> Phase 2 full close + width+cam2 verdict; default False)",
    )
    ap.add_argument("--record", action="store_true", help="enable data-engine per-cycle recording + skills.jsonl")
    ap.add_argument("--skill-log-dir", default="data/skill_logs", help="folder for <episode_id>.skills.jsonl")
    ap.add_argument("--skills-gcs", default="", help="optional gs:// destination to auto-upload skill logs (or SKILLS_SRC)")
    ap.add_argument("--pipeline-status", default="", help="path to scripts/pipeline.sh pipeline_status.json")
    ap.add_argument("--step-delay", type=float, default=0.4, help="dry-run simulated step duration (s)")
    return ap


_build_arg_parser = build_arg_parser


def _fallback_platform_kwargs(args: argparse.Namespace) -> dict[str, object]:
    """Extract flip-mode, rim-wall, and optional raised-platform Flip Plan kwargs from parsed CLI args."""
    return {
        "flip_mode": args.flip_mode,
        "rim_wall": args.rim_wall,
        "staging_pad_height_m": args.staging_pad_height_m,
        "pad_overhang_clear": args.pad_overhang_clear,
        "flip_tilt_deg": args.flip_tilt_deg,
        "staging_pad_xy": tuple(args.staging_pad_xy) if args.staging_pad_xy is not None else None,
    }


def build_inspector(args: argparse.Namespace, *, live: bool) -> Inspector:
    """Wire AnomalyInspector / forgis.defect + optional Cosmos Reason 2 explainer into CompositeInspector.

    Keeps `cosmos_has_vote=False` unless `--cosmos-vote` is explicitly passed (PLAN.md §5.3).
    """
    explainer: CosmosReason2Inspector | None = None
    if args.cosmos_url:
        explainer = CosmosReason2Inspector(
            endpoint_url=args.cosmos_url,
            model=args.cosmos_model,
            reference_dir=args.cosmos_ref_dir or None,
        )
    elif args.cosmos_ref_dir:
        print(
            "NOTE: --cosmos-ref-dir was provided without --cosmos-url; Cosmos explainer is disabled.",
            file=sys.stderr,
        )

    if args.anomaly_model:
        anomaly = AnomalyInspector.from_file(args.anomaly_model)
        return CompositeInspector(
            defect_fn=anomaly,
            explainer=explainer,
            cosmos_has_vote=bool(args.cosmos_vote),
        )

    if live:
        return CompositeInspector(explainer=explainer, cosmos_has_vote=bool(args.cosmos_vote))

    if explainer is not None:
        mock = MockInspector(delay_s=0.0)
        return CompositeInspector(
            defect_fn=lambda _: mock.inspect(b""),
            explainer=explainer,
            cosmos_has_vote=bool(args.cosmos_vote),
        )
    return MockInspector(delay_s=args.step_delay)


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    stage1_mode = "scripted" if args.fallback else args.stage1
    stage2_mode = "scripted" if args.fallback else args.stage2
    recorder = None

    if args.live or args.fallback:
        from forgis.cell import connect
        from forgis.fallback_pick import FallbackPolicyRunner

        # Dedicated Cell handles:
        #   move_cell (60s): blocking move_l/move_j in FallbackPolicyRunner & go_home (never time out mid-move!)
        #   ctrl_cell (15s): servo + state polling (tolerates venue Wi-Fi spikes while estop_cell stays at 1.5s)
        #   estop_cell (1.5s): dedicated lock-free E-STOP handle
        #   cam_cells (15s): parallel cam1/cam2 handles matching cell_monitor's 15s timeout for 3-8s Wi-Fi JPEGs
        move_cell = connect(timeout_s=60.0)
        ctrl_cell = connect(timeout_s=15.0)
        estop_cell = connect(timeout_s=1.5)
        cam_cells = (
            None
            if args.no_parallel_cams
            else {"cam1": connect(timeout_s=15.0), "cam2": connect(timeout_s=15.0)}
        )
        policy_fn = None
        if args.groot_host:
            from forgis.groot_client import GrootPolicy

            token = args.groot_token or os.environ.get("GROOT_API_TOKEN") or None
            kwargs = {"host": args.groot_host, "port": args.groot_port, "api_token": token}
            if args.groot_jpeg > 0:
                kwargs["jpeg_quality"] = args.groot_jpeg
            policy_fn = GrootPolicy(**kwargs)

        frame_source = None
        if args.frame_server:
            from forgis.frame_client import FrameServerCams

            from forgis.frame_client import FrameServerError

            frame_source = FrameServerCams(args.frame_server, token=os.environ.get("CELL_TOKEN", ""))
            try:  # find a dead server or cameras in full mode now, not as an E-STOP in the first learned stage
                frame_source.image_pair()
            except FrameServerError as exc:
                raise SystemExit(f"--frame-server {args.frame_server}: {exc}") from exc
        learned_runner = LiveCellPolicyRunner(
            cell=ctrl_cell,
            policy_fn=policy_fn,
            estop_cell=estop_cell,
            cam_cells=cam_cells,
            stop_and_go=args.stop_and_go,
            stop_and_go_steps=args.stop_and_go_steps,
            frame_source=frame_source,
            stage1_timeout_s=args.stage1_timeout,
            stage1_handover=args.stage1_handover,
            hover_max_misses=args.stage1_hover_misses,
            stage1_min_tcp_z_m=args.stage1_min_tcp_z,
        )
        fallback_runner = FallbackPolicyRunner(
            cell=move_cell,
            estop_cell=estop_cell,
            cam_cells=cam_cells,
            dry_run_motions=args.dry_run_motions,
            use_two_phase_close=bool(args.two_phase_close),
            **_fallback_platform_kwargs(args),
        )
        inspector = build_inspector(args, live=True)
        if args.record:
            recorder = DataEngineRecorder(
                ctrl_cell,
                skill_log_dir=args.skill_log_dir,
                gcs_skills_dest=args.skills_gcs or None,
            )
        label = (
            f"LIVE UR12e_2 (S1={stage1_mode}, S2={stage2_mode}, flip={args.flip_mode}:{args.rim_wall})"
            + (", HOVER-ONLY" if args.hover_only else "")
            + (", 2-phase-close" if args.two_phase_close else "")
        )
    else:
        learned_runner = DryRunPolicyRunner(step_delay_s=args.step_delay)
        fallback_runner = learned_runner
        inspector = build_inspector(args, live=False)
        if args.record:
            recorder = DataEngineRecorder(
                None,
                skill_log_dir=args.skill_log_dir,
                gcs_skills_dest=args.skills_gcs or None,
            )
        label = (
            f"DRY-RUN (S1={stage1_mode}, S2={stage2_mode}, flip={args.flip_mode}:{args.rim_wall})"
            + (", HOVER-ONLY" if args.hover_only else "")
            + (", 2-phase-close" if args.two_phase_close else "")
        )

    orch = KittingOrchestrator(
        runner=learned_runner,
        fallback_runner=fallback_runner,
        inspector=inspector,
        stage1_mode=stage1_mode,
        stage2_mode=stage2_mode,
        flip_mode=args.flip_mode,
        rim_wall=args.rim_wall,
        color_conditioned_stage1=not args.color_agnostic_stage1,
        instruction=args.instruction,
        min_confidence=args.min_confidence,
        recorder=recorder,
        data_engine_mode=args.record,
        pipeline_status_path=args.pipeline_status or None,
        hover_only=args.hover_only,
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
