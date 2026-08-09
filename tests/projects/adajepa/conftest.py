import sys
from pathlib import Path

# Shared dummies: training_helpers (smoke encoder/decoder/dataset),
# planning_helpers (dummy env, scripted sub-planner), and this project's
# adajepa_helpers — all also resolved from hydra _target_ strings.
_TESTS = Path(__file__).parents[2]
for _path in (_TESTS / "training", _TESTS / "planning", Path(__file__).parent):
    sys.path.insert(0, str(_path))
