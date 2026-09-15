import sys
from pathlib import Path

# Make ogbench_helpers importable by name from the OGBench test modules.
sys.path.insert(0, str(Path(__file__).parent))
