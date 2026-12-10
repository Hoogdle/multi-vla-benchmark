"""GR00T config for 10 Hz Chair observations and dense 50 Hz action chunks."""

from .data_config_ready_done6 import ChairReadyDone6DataConfig


class ChairReadyDone6Anchor10DataConfig(ChairReadyDone6DataConfig):
    # Previous and current 10 Hz anchors on the immutable dense 50 Hz grid.
    state_indices = [-5, 0]
