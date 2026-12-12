"""Isaac-GR00T's inference server (gr00t/eval/run_gr00t_server.py, same flags) that also takes video frames as JPEG
bytes, as GrootPolicy(..., jpeg_quality=90) sends them: two 640x480 frames are ~60-90 KB instead of 1.8 MB raw.

From the Isaac-GR00T checkout on the GPU box:
    uv run python <forgis-hack>/scripts/groot_server.py --model-path <checkpoint> --embodiment-tag NEW_EMBODIMENT \
        --modality-config-path <forgis-hack>/config/groot/ur12e_config.py --port 5555
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gr00t.eval.run_gr00t_server as run  # noqa: E402
import tyro  # noqa: E402

from forgis.groot_client import decode_video  # noqa: E402


class JpegVideo:
    """The policy, with JPEG video entries decoded before get_action; everything else passes through."""

    def __init__(self, policy):
        self.policy = policy

    def get_action(self, observation, options=None):
        return self.policy.get_action(decode_video(observation), options)

    def __getattr__(self, name):
        return getattr(self.policy, name)


class JpegPolicyServer(run.PolicyServer):
    def __init__(self, policy, **kwargs):
        super().__init__(policy=JpegVideo(policy), **kwargs)


if __name__ == "__main__":
    run.PolicyServer = JpegPolicyServer
    run.main(tyro.cli(run.ServerConfig))
