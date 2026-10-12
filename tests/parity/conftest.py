"""Opt-in numerical parity against the reference TD-MPC2 (nicklashansen/tdmpc2).

Collected only when ``TDMPC2_REF`` points at the reference clone's inner ``tdmpc2/``
package directory. The reference needs its pinned torch / tensordict, so the suite
runs from an interpreter that has those and imports ``jepa_agent`` from this
checkout's ``src`` (projects/tdmpc2/README.md, "Reference parity").
"""

import os
import pathlib
import sys

REF = os.environ.get("TDMPC2_REF")
if not REF:
    collect_ignore_glob = ["test_*.py"]
else:
    for path in (str(pathlib.Path(__file__).resolve().parents[2] / "src"), REF):
        if path not in sys.path:
            sys.path.insert(0, path)

    from common import layers as _rl
    from torch import nn

    def _ensemble_apply(self, fn, recurse=True):
        # The reference Ensemble keeps a stateless template module on the meta device
        # and swaps the real parameters in at call time. torch >= 2.6 refuses to `.to()`
        # a module holding meta parameters, so move only the real parameters.
        nn.Module._apply(self.params, fn, recurse)
        return self

    try:  # only when the installed torch refuses the reference's own `.to()`
        _rl.Ensemble([nn.Linear(2, 2), nn.Linear(2, 2)]).to("cpu")
    except NotImplementedError:
        _rl.Ensemble._apply = _ensemble_apply
