"""GR00T N1.7 modality config for UR12e_2 datasets written by scripts/mcap_to_lerobot.py.

Passed to Isaac-GR00T as --modality-config-path (training, stats, open-loop eval). Keys match the dataset's
meta/modality.json: video front (cam1, fixed) and wrist (cam2), state/action single_arm (6 joints, rad) and gripper
(0 open .. 1 closed). Modelled on Isaac-GR00T's examples/SO100/so100_config.py.
"""

from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import ActionConfig, ActionFormat, ActionRepresentation, ActionType, ModalityConfig

ur12e_config = {
    "video": ModalityConfig(delta_indices=[0], modality_keys=["front", "wrist"]),
    "state": ModalityConfig(delta_indices=[0], modality_keys=["single_arm", "gripper"]),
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

register_modality_config(ur12e_config, embodiment_tag=EmbodimentTag.NEW_EMBODIMENT)
