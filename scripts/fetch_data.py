#!/usr/bin/env python
"""Fetch a published collection into $DATASET_DIR — `bin/ja data fetch <name>`,
or `uv run python scripts/fetch_data.py fetch <name>`.
The logic lives in jepa_agent.hub so it also works from an installed wheel."""

import sys

from jepa_agent.hub import main

if __name__ == "__main__":
    sys.exit(main())
