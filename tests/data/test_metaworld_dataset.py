import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("einops")

import numpy as np  # noqa: E402

from jepa_agent.data.envs.metaworld import (  # noqa: E402
    MetaworldDataset,
    load_metaworld_slice_train_val,
)

N_TRAJ, T_MAX, H = 6, 10, 16
SEQ_LENGTHS = [10, 8, 10, 9, 10, 10]
STATE_DIM, PROPRIO_DIM, ACTION_DIM = 9, 4, 4  # e.g. drawer-ish state, hand4 proprio, MW action


@pytest.fixture
def dataset_dir(tmp_path):
    g = torch.Generator().manual_seed(0)
    states = torch.randn(N_TRAJ, T_MAX, STATE_DIM, generator=g)
    proprios = torch.randn(N_TRAJ, T_MAX, PROPRIO_DIM, generator=g) + 5.0  # non-zero mean
    actions = torch.rand(N_TRAJ, T_MAX, ACTION_DIM, generator=g) - 0.5
    torch.save(states, tmp_path / "states.pth")
    torch.save(proprios, tmp_path / "proprios.pth")
    torch.save(actions, tmp_path / "actions.pth")
    torch.save(torch.tensor(SEQ_LENGTHS, dtype=torch.long), tmp_path / "seq_lengths.pth")
    obs_dir = tmp_path / "obses"
    obs_dir.mkdir()
    for i in range(N_TRAJ):
        frames = torch.randint(0, 256, (T_MAX, H, H, 3), dtype=torch.uint8, generator=g)
        torch.save(frames, obs_dir / f"episode_{i:03d}.pth")
    return tmp_path


def test_dataset_variable_lengths_and_shapes(dataset_dir):
    ds = MetaworldDataset(data_path=str(dataset_dir), normalize_action=False)
    assert len(ds) == N_TRAJ
    assert ds.get_seq_length(1) == 8
    assert (ds.state_dim, ds.proprio_dim, ds.action_dim) == (STATE_DIM, PROPRIO_DIM, ACTION_DIM)
    obs, act, state, info = ds[1]
    assert obs["visual"].shape == (8, 3, H, H)  # HWC on disk -> CHW served
    assert obs["visual"].dtype == torch.float32 and obs["visual"].max() <= 1.0
    assert obs["proprio"].shape == (8, PROPRIO_DIM)
    assert act.shape == (8, ACTION_DIM) and state.shape == (8, STATE_DIM)
    assert info == {}


def test_proprio_is_separate_from_state(dataset_dir):
    # Meta-World stores proprio distinctly from the raw state (unlike point_maze,
    # where proprio is a slice of the state), so both tensors must load.
    ds = MetaworldDataset(data_path=str(dataset_dir), normalize_action=False)
    assert ds.proprios.shape == (N_TRAJ, T_MAX, PROPRIO_DIM)
    assert ds.states.shape == (N_TRAJ, T_MAX, STATE_DIM)


def test_stats_exclude_padding_and_states_stay_raw(dataset_dir):
    ds = MetaworldDataset(data_path=str(dataset_dir), normalize_action=True)
    # padding steps beyond seq_length must not skew the stats
    valid_states = torch.vstack([ds.states[i, : SEQ_LENGTHS[i]] for i in range(N_TRAJ)])
    assert torch.allclose(ds.state_mean, valid_states.mean(dim=0), atol=1e-5)
    # proprios are normalized in place (~zero mean over valid steps); states are kept raw
    valid_proprios = torch.vstack([ds.proprios[i, : SEQ_LENGTHS[i]] for i in range(N_TRAJ)])
    assert valid_proprios.mean(0).abs().max() < 0.3
    # states are never normalized in place -> identical to what was written on disk
    raw_states = torch.load(dataset_dir / "states.pth", weights_only=True).float()
    assert torch.equal(ds.states, raw_states)


def test_loader_train_val_split(dataset_dir):
    np.random.seed(0)  # noqa: NPY002 -- the slicer's permutation reads the global RNG
    slicers, traj = load_metaworld_slice_train_val(
        transform=None,
        n_rollout=None,
        data_path=str(dataset_dir),
        split_ratio=0.5,
        num_hist=2,
        num_pred=1,
        frameskip=1,
    )
    assert set(slicers) == {"train", "valid"}
    assert len(slicers["train"]) > 0 and len(slicers["valid"]) > 0
    obs, act, _state = slicers["train"][0]
    assert obs["visual"].shape == (3, 3, H, H)  # num_hist + num_pred frames
    assert obs["proprio"].shape == (3, PROPRIO_DIM)
    assert act.shape == (3, ACTION_DIM)
    assert traj["train"].get_seq_length(0) in SEQ_LENGTHS


def test_minimal_train_and_val_step(dataset_dir):
    """Super-minimal end-to-end: the MW train/val slices feed a one-step optimization
    (train: loss.backward + step changes params) and a no-grad val pass, all on CPU."""
    torch.manual_seed(0)
    np.random.seed(0)  # noqa: NPY002 -- slicer permutation reads the global RNG
    slicers, _ = load_metaworld_slice_train_val(
        transform=None,
        data_path=str(dataset_dir),
        split_ratio=0.5,
        num_hist=2,
        num_pred=1,
        frameskip=1,
    )
    from torch.utils.data import DataLoader

    train_loader = DataLoader(slicers["train"], batch_size=4, shuffle=True)
    val_loader = DataLoader(slicers["valid"], batch_size=4)
    # toy dynamics head: predict the next proprio from the current one
    model = torch.nn.Linear(PROPRIO_DIM, PROPRIO_DIM)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)

    obs, _act, _state = next(iter(train_loader))
    proprio = obs["proprio"]  # (B, num_frames, Dp)
    loss = torch.nn.functional.mse_loss(model(proprio[:, 0]), proprio[:, 1])
    opt.zero_grad()
    loss.backward()
    grad = model.weight.grad
    opt.step()
    assert torch.isfinite(loss)
    assert grad is not None and grad.abs().sum() > 0  # a real gradient flowed

    with torch.no_grad():
        vobs, _, _ = next(iter(val_loader))
        vprop = vobs["proprio"]
        vloss = torch.nn.functional.mse_loss(model(vprop[:, 0]), vprop[:, 1])
    assert torch.isfinite(vloss)
