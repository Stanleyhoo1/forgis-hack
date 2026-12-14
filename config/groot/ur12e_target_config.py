"""GR00T N1.7 modality config for UR12e_2 stage-1 datasets WITH a target (hindsight goal) state key.

Copy of config/groot/ur12e_config.py with one more state key: "target" (2 dims), the TCP (x, y) in the robot base frame
(m) where the episode ends (the hover), written by relabel_target.py into observation.state[7:9]
(meta/modality.json state.target). Actions are unchanged: single_arm RELATIVE (to state.single_arm, matched by key name)
and gripper ABSOLUTE; "target" has no action key and is only normalised (min/max with q01/q99, clipped to [-1, 1]) and
concatenated into the state vector after single_arm and gripper (9 of max_state_dim 132).
At inference the client must send state.target (1, 1, 2) float32 in every observation.
"""

from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import ActionConfig, ActionFormat, ActionRepresentation, ActionType, ModalityConfig

ur12e_target_config = {
    "video": ModalityConfig(delta_indices=[0], modality_keys=["front", "wrist"]),
    "state": ModalityConfig(delta_indices=[0], modality_keys=["single_arm", "gripper", "target"]),
    "action": ModalityConfig(
        delta_indices=list(range(0, 16)),  # 16 steps at 15 fps: about 1 s chunks, as the servo wants
        modality_keys=["single_arm", "gripper"],
        action_configs=[
            ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
            ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
        ],
    ),
    "language": ModalityConfig(delta_indices=[0], modality_keys=["annotation.human.task_description"]),
}

register_modality_config(ur12e_target_config, embodiment_tag=EmbodimentTag.NEW_EMBODIMENT)
