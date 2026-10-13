import pytest

torch = pytest.importorskip("torch")

import numpy as np  # noqa: E402

from jepa_agent.planning.objectives import OBJECTIVES, create_objective_fn  # noqa: E402

B, T, P, D = 2, 3, 4, 5


def make_z(seed=0, proprio=True):
    g = torch.Generator().manual_seed(seed)
    z = {"visual": torch.rand(B, T, P, D, generator=g)}
    if proprio:
        z["proprio"] = torch.rand(B, T, D, generator=g)
    return z  # ablated proprio: no key, as encoder.split returns it


def test_last_matches_manual():
    fn = create_objective_fn(alpha=0.5, base=1.0, mode="last")
    pred, tgt = make_z(0), make_z(1)
    tgt = {k: v[:, -1:] for k, v in tgt.items()}  # goals have one frame
    loss = fn(pred, tgt)
    assert loss.shape == (B,)

    expected_visual = ((pred["visual"][:, -1:] - tgt["visual"]) ** 2).mean(dim=(1, 2, 3))
    expected_proprio = ((pred["proprio"][:, -1:] - tgt["proprio"]) ** 2).mean(dim=(1, 2))
    assert torch.allclose(loss, expected_visual + 0.5 * expected_proprio)


def test_all_uniform_when_base_one():
    fn = create_objective_fn(alpha=0.0, base=1.0, mode="all")
    pred, tgt = make_z(0), make_z(1)
    loss = fn(pred, tgt)
    assert loss.shape == (B,)

    per_frame = ((pred["visual"] - tgt["visual"]) ** 2).mean(dim=(2, 3))  # (B, T)
    expected = (per_frame / T).mean(dim=1)
    assert torch.allclose(loss, expected)


def test_all_base_weights_later_frames_more():
    tgt = make_z(1)
    # Make only the last frame wrong: a larger base must weight the error more.
    pred_last_bad = {
        "visual": tgt["visual"].clone(),
        "proprio": tgt["proprio"].clone(),
    }
    pred_last_bad["visual"][:, -1] += 1.0
    small = create_objective_fn(alpha=0.0, base=1.0, mode="all")(pred_last_bad, tgt)
    large = create_objective_fn(alpha=0.0, base=4.0, mode="all")(pred_last_bad, tgt)
    assert (large > small).all()


def test_staged_switches_at_horizon():
    alpha, base = 0.3, 2.0
    staged = create_objective_fn(alpha, base, mode="staged")
    fn_last = create_objective_fn(alpha, base, mode="last")
    fn_all = create_objective_fn(alpha, base, mode="all")
    pred, tgt_all = make_z(0), make_z(1)
    tgt_last = {k: v[:, -1:] for k, v in tgt_all.items()}

    # early steps: terminal match only
    assert torch.allclose(staged(pred, tgt_last, step=0), fn_last(pred, tgt_last))
    # from step T-1 on: full-horizon objective
    assert torch.allclose(staged(pred, tgt_all, step=T - 1), fn_all(pred, tgt_all))
    # step=None: full-horizon objective
    assert torch.allclose(staged(pred, tgt_all, step=None), fn_all(pred, tgt_all))


@pytest.mark.parametrize("mode", sorted(OBJECTIVES))
def test_proprio_none_is_visual_only(mode):
    """With proprio ablated the objective degrades to the visual term."""
    fn = create_objective_fn(alpha=100.0, base=1.0, mode=mode)
    pred, tgt = make_z(0, proprio=False), make_z(1, proprio=False)
    if mode == "last":
        tgt = {k: v[:, -1:] for k, v in tgt.items()}
    loss = fn(pred, tgt, step=None)
    assert loss.shape == (B,)
    assert torch.isfinite(loss).all()

    # alpha must not matter when there is no proprio
    fn0 = create_objective_fn(alpha=0.0, base=1.0, mode=mode)
    assert torch.allclose(loss, fn0(pred, tgt, step=None))


def test_unknown_mode_raises():
    with pytest.raises(ValueError, match="Unknown objective mode"):
        create_objective_fn(alpha=1.0, base=1.0, mode="nope")


def test_all_accepts_explicit_coeffs():
    fn = create_objective_fn(alpha=0.0, base=1.0, mode="all")
    pred, tgt = make_z(0), make_z(1)
    coeffs = torch.tensor(np.array([1.0, 0.0, 0.0], dtype=np.float32))
    loss = fn(pred, tgt, coeffs=coeffs)
    per_frame = ((pred["visual"] - tgt["visual"]) ** 2).mean(dim=(2, 3))
    expected = (per_frame * coeffs).mean(dim=1)
    assert torch.allclose(loss, expected)
