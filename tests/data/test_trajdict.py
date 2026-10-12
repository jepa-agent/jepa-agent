import numpy as np
import pytest

torch = pytest.importorskip("torch")

from jepa_agent.data.trajdict import (  # noqa: E402
    aggregate_dct,
    concat_trajdict,
    sample_tensors,
    slice_trajdict_with_t,
)
from jepa_agent.helpers import move_to_device  # noqa: E402


def test_slice_trajdict_with_t_defaults_to_longest_time_axis():
    d = {"a": torch.arange(12).reshape(1, 12), "b": torch.arange(6).reshape(1, 6)}
    out = slice_trajdict_with_t(d, start_idx=2)
    assert out["a"].shape == (1, 10)
    assert out["b"].shape == (1, 4)


def test_slice_trajdict_with_t_step():
    d = {"a": torch.arange(10).reshape(1, 10)}
    out = slice_trajdict_with_t(d, start_idx=0, end_idx=10, step=2)
    assert torch.equal(out["a"], torch.tensor([[0, 2, 4, 6, 8]]))


def test_concat_trajdict_torch_and_numpy():
    t = {"x": torch.ones(2, 3, 4)}
    n = {"x": np.ones((2, 3, 4))}
    assert concat_trajdict([t, t])["x"].shape == (2, 6, 4)
    assert concat_trajdict([n, n])["x"].shape == (2, 6, 4)


def test_concat_trajdict_rejects_other_types():
    with pytest.raises(TypeError):
        concat_trajdict([{"x": [1, 2]}, {"x": [3, 4]}])


def test_aggregate_dct_stacks_new_leading_axis():
    dcts = [{"v": torch.zeros(3), "s": np.zeros(2)} for _ in range(4)]
    out = aggregate_dct(dcts)
    assert out["v"].shape == (4, 3)
    assert out["s"].shape == (4, 2)
    assert isinstance(out["v"], torch.Tensor)
    assert isinstance(out["s"], np.ndarray)


def test_sample_tensors_with_explicit_indices_skips_none():
    tensors = [torch.arange(10), None, torch.arange(10, 20)]
    out = sample_tensors(tensors, n=2, indices=[1, 3])
    assert torch.equal(out[0], torch.tensor([1, 3]))
    assert out[1] is None
    assert torch.equal(out[2], torch.tensor([11, 13]))


def test_move_to_device_keeps_non_tensors():
    d = {"a": torch.ones(2), "b": "keep"}
    out = move_to_device(d, "cpu")
    assert out["a"].device.type == "cpu"
    assert out["b"] == "keep"
