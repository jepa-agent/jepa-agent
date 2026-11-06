import re
import subprocess
import sys

import jepa_agent


def test_package_imports() -> None:
    assert hasattr(jepa_agent, "__version__")


def test_package_import_pulls_no_heavy_dependency() -> None:
    """The public names resolve on first use, so a core install imports the
    package without torch, gymnasium or a simulator."""
    code = (
        "import sys, jepa_agent\n"
        "heavy = {'torch', 'gymnasium', 'pymunk', 'mujoco'} & set(sys.modules)\n"
        "assert not heavy, heavy\n"
        "assert sorted(jepa_agent.__all__) == sorted(set(jepa_agent.__all__))\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_version_is_pep440() -> None:
    assert re.fullmatch(r"\d+\.\d+\.\d+(\.(dev|post)\d+)?([ab]|rc\d+)?", jepa_agent.__version__)


def test_make_env_needs_no_gymnasium() -> None:
    """The registry and its factories import without gymnasium; only the gym
    view and the gymnasium ids need it."""
    code = (
        "import sys\n"
        "sys.modules['gymnasium'] = None\n"  # makes `import gymnasium` raise ImportError
        "from jepa_agent.envs.registration import make_env, register_env\n"
        "assert callable(make_env) and callable(register_env)\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
