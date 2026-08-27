import sys
from pathlib import Path

# The shared test doubles (tiny world model, preprocessor, dummy env) live
# with the planning helpers; make them importable by name here too.
sys.path.insert(0, str(Path(__file__).parent.parent / "planning"))
