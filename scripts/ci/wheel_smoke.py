#!/usr/bin/env python
"""Smoke a built wheel the way a stranger would install it (issue #66).

    uv build && uv run --no-project python scripts/ci/wheel_smoke.py dist/jepa_agent-*.whl

Checks the wheel carries the packaged configs and nothing from the repo around
them, then installs it into fresh venvs — the core first, then with the ``train``
extra (CPU torch) — and runs the smoke from the work dir, so the checkout is
never on ``sys.path``: import ``jepa_agent``, compose the ``train`` config
through ``pkg://jepa_agent.configs``, and, with the extra, build a tiny world
model and take one CPU step through it.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from importlib.metadata import version as installed_version
from importlib.util import find_spec
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "jepa_agent"
DIST = "jepa-agent"

TEST_FILE = re.compile(r"^(test_.+|.+_test|conftest)\.py$")

# A from-scratch CPU model: the dino encoders would fetch weights from
# torch.hub, so SmallResNet stands in; the decoder is dropped (the documented
# model/head@...=none + model/objective=latent combo) and the predictor is one
# layer. 224px is SmallResNet's fixed input size.
TINY_MODEL = [
    "model/encoder=small_resnet",
    "model.encoder.dim=32",
    "model/head@model.heads.decoder=none",
    "model/objective=latent",
    "model.predictor.depth=1",
    "model.predictor.heads=2",
    "model.predictor.mlp_dim=32",
    "model.predictor.num_hist=2",
    "model.predictor.num_pred=1",
    "model.action_emb_dim=4",
    "model.proprio_emb_dim=4",
]


def check_contents(wheel: Path) -> None:
    """The wheel ships the packaged configs, and no test or project files."""
    src = REPO_ROOT / "src" / PACKAGE
    expected = {str(p.relative_to(src)) for p in (src / "configs").rglob("*.yaml")}
    assert expected, f"no configs under {src / 'configs'}"

    with zipfile.ZipFile(wheel) as zf:
        names = zf.namelist()
    got = {
        n.removeprefix(f"{PACKAGE}/")
        for n in names
        if n.startswith(f"{PACKAGE}/configs/") and n.endswith(".yaml")
    }
    assert expected == got, (
        f"configs in the wheel differ from the checkout: missing {sorted(expected - got)},"
        f" unexpected {sorted(got - expected)}"
    )

    top = {n.split("/")[0] for n in names}
    stray = {d for d in top if d != PACKAGE and not d.endswith(".dist-info")}
    assert not stray, f"the wheel carries files outside the package: {sorted(stray)}"
    inside = [n for n in names if n.startswith(f"{PACKAGE}/")]
    test_like = [
        n
        for n in inside
        if {"tests", "projects", "scripts"} & set(Path(n).parts[1:-1])
        or TEST_FILE.match(Path(n).name)
    ]
    assert not test_like, f"the wheel carries test or project files: {test_like}"


def install_and_smoke(wheel: Path, extra: str | None) -> None:
    """A fresh venv, the wheel installed into it, then the smoke from its work dir."""
    stage = extra or "core"
    work = Path(tempfile.mkdtemp(prefix=f"wheel-smoke-{stage}-"))
    try:
        subprocess.run(["uv", "venv", str(work / "venv")], check=True)
        spec = f"{wheel}[{extra}]" if extra else str(wheel)
        # The smoke is a CPU smoke: the pytorch CPU wheels, not the CUDA ones.
        env = {**os.environ, "UV_TORCH_BACKEND": "cpu"} if extra else None
        # --prerelease if-necessary resolves what a stranger gets from a bare
        # `pip install`: without it the repo's [tool.uv] prerelease = "allow"
        # (a mani_skill lock need) leaks in and pre-releases win.
        subprocess.run(
            [
                "uv",
                "pip",
                "install",
                "--prerelease",
                "if-necessary",
                "--python",
                str(work / "venv" / "bin" / "python"),
                spec,
            ],
            check=True,
            env=env,
        )
        # A copy of this script in the work dir: sys.path[0] is then the work
        # dir, so the smoke sees only the wheel's install, never the checkout.
        smoke = work / "wheel_smoke.py"
        shutil.copy(Path(__file__), smoke)
        subprocess.run(
            [str(work / "venv" / "bin" / "python"), str(smoke), "--smoke", stage],
            check=True,
            cwd=work,
        )
    except subprocess.CalledProcessError:
        sys.exit(f"{stage}: smoke failed, work dir kept for inspection: {work}")
    shutil.rmtree(work, ignore_errors=True)


def smoke(stage: str) -> None:
    """Runs inside the fresh venv, from the work dir — never from the checkout."""
    import jepa_agent

    installed = Path(jepa_agent.__file__).parent
    assert installed.is_relative_to(sys.prefix), (
        f"jepa_agent imported from {installed}, not from the venv at {sys.prefix}"
    )
    assert jepa_agent.__version__ == installed_version(DIST), (
        f"__version__ is {jepa_agent.__version__}, installed distribution is"
        f" {installed_version(DIST)}"
    )

    from hydra import compose, initialize_config_module

    with initialize_config_module(config_module=f"{PACKAGE}.configs", version_base="1.3"):
        cfg = compose(config_name="train", overrides=TINY_MODEL)
    assert cfg.env.name == "pusht"
    assert not cfg.model.heads.decoder  # model/head@...=none composes to an empty node
    print(f"[{stage}] jepa_agent {jepa_agent.__version__} imported from {installed}")

    if stage == "core":
        # The core install has no torch; the model build needs the train extra.
        assert find_spec("torch") is None, "the core install pulled in torch"
        print(f"[{stage}] core install: no torch, skipping the model build")
        return

    import torch

    from jepa_agent.models.build import build_jepa_wm
    from jepa_agent.models.jepa_wm import JEPAWorldModel

    torch.manual_seed(0)
    model = build_jepa_wm(cfg.model, action_dim=2, proprio_dim=2)
    assert isinstance(model, JEPAWorldModel)
    t = model.num_hist + model.num_pred
    obs = {"visual": torch.rand(1, t, 3, 224, 224), "proprio": torch.rand(1, t, 2)}
    out = model(obs, torch.rand(1, t, 2))
    out.loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[{stage}] train extra: world model on CPU ({n_params:,} params), "
        f"loss {out.loss.item():.4f}, backward ok"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", nargs="?", type=Path, help="path to the built wheel")
    parser.add_argument(
        "--smoke",
        help="internal: run the in-process smoke (the stage name is only for the log)",
    )
    args = parser.parse_args()
    if args.smoke:
        smoke(args.smoke)
        return
    assert args.wheel, "the path to the built wheel is required"
    check_contents(args.wheel)
    install_and_smoke(args.wheel, None)
    install_and_smoke(args.wheel, "train")
    print("wheel smoke passed")


if __name__ == "__main__":
    main()
