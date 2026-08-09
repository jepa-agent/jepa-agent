import sys
from pathlib import Path

# training_helpers provides the smoke encoder/decoder/dataset (also resolved
# from hydra _target_ strings and checkpoint config snapshots).
sys.path.insert(0, str(Path(__file__).parent.parent / "training"))
