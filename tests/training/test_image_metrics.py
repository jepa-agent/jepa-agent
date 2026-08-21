import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("skimage")

from jepa_agent.training import metrics  # noqa: E402


def make_pair(seed=0, b=2, hw=64):
    g = torch.Generator().manual_seed(seed)
    img = torch.rand(b, 3, hw, hw, generator=g) * 2 - 1
    noisy = (img + 0.1 * torch.randn(b, 3, hw, hw, generator=g)).clamp(-1, 1)
    return img, noisy


def test_psnr_ssim_identical_and_noisy():
    img, noisy = make_pair()
    assert metrics.psnr(img, img) == float("inf")
    assert metrics.ssim(img, img) == pytest.approx(1.0)
    assert metrics.psnr(img, noisy) < 30.0
    assert metrics.ssim(img, noisy) < 0.99


def test_metrics_order_with_degradation():
    img, noisy = make_pair()
    very_noisy = (img + 0.5 * torch.randn_like(img)).clamp(-1, 1)
    assert metrics.psnr(img, noisy) > metrics.psnr(img, very_noisy)
    assert metrics.ssim(img, noisy) > metrics.ssim(img, very_noisy)


def lpips_available():
    try:
        metrics._lpips_model("alex", "cpu")
        return True
    except Exception:  # missing package or no network for backbone weights
        return False


@pytest.mark.skipif(not lpips_available(), reason="lpips weights unavailable")
def test_lpips_and_eval_images():
    img, noisy = make_pair(hw=64)
    assert metrics.lpips(img, img, net="alex") == pytest.approx(0.0, abs=1e-5)
    assert metrics.lpips(img, noisy, net="alex") > 0.0
    # model instance is cached per (net, device)
    assert metrics._lpips_model("alex", "cpu") is metrics._lpips_model("alex", "cpu")

    scores = metrics.eval_images(img, noisy, lpips_net="alex")
    assert set(scores) == {"l1", "mse", "psnr", "ssim", "lpips"}
    assert all(isinstance(v, float) for v in scores.values())
    assert scores["mse"] == pytest.approx(float(((img - noisy) ** 2).mean()), rel=1e-5)
