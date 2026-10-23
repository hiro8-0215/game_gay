"""Bind the shared saturation logic to the cross-game protocol."""

import crossgame_config as config
from crossgame_evaluation import evaluate_pair
import saturator as _shared


_shared.config = config
_shared.evaluate_pair = evaluate_pair
SaturationDetector = _shared.SaturationDetector

