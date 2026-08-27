import sys
from pathlib import Path

# Make training_helpers importable by name, including from hydra _target_
# strings resolved inside the code under test.
sys.path.insert(0, str(Path(__file__).parent))
