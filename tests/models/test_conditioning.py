import pytest

torch = pytest.importorskip("torch")

from jepa_agent.models.conditioning import FeatureConcat, TokenConcat  # noqa: E402

B, T, P, D = 2, 4, 6, 8
D_PROPRIO, D_ACTION = 3, 5


def make_embs(proprio: bool = True):
    visual = torch.randn(B, T, P, D)
    prop = torch.randn(B, T, D_PROPRIO) if proprio else None
    act = torch.randn(B, T, D_ACTION)
    return visual, prop, act


class TestTokenConcat:
    def make(self, proprio=True):
        return TokenConcat(
            proprio_emb_dim=D if proprio else 0,
            action_emb_dim=D,
        )

    def test_round_trip(self):
        cond = self.make()
        visual = torch.randn(B, T, P, D)
        prop, act = torch.randn(B, T, D), torch.randn(B, T, D)
        z = cond.concat(visual, prop, act)
        assert z.shape == (B, T, P + 2, D)
        z_obs, z_act = cond.separate(z)
        assert torch.equal(z_obs["visual"], visual)
        assert torch.equal(z_obs["proprio"], prop)
        assert torch.equal(z_act, act)

    def test_legacy_slicing_equivalence(self):
        cond = self.make()
        z = torch.randn(B, T, P + 2, D)
        assert torch.equal(cond.visual(z), z[:, :, :-2, :])
        assert torch.equal(cond.proprio(z), z[:, :, -2, :])
        assert torch.equal(cond.visual_proprio(z), z[:, :, :-1, :])

    def test_replace_actions_in_place(self):
        cond = self.make()
        z = torch.randn(B, T, P + 2, D)
        new_act = torch.randn(B, T, D)
        out = cond.replace_actions(z, new_act)
        assert out is z
        assert torch.equal(z[:, :, -1, :], new_act)

    def test_no_proprio(self):
        cond = self.make(proprio=False)
        visual, _, act = torch.randn(B, T, P, D), None, torch.randn(B, T, D)
        z = cond.concat(visual, None, act)
        assert z.shape == (B, T, P + 1, D)
        z_obs, z_act = cond.separate(z)
        assert torch.equal(z_obs["visual"], visual)
        assert z_obs["proprio"] is None
        assert cond.proprio(z) is None
        assert torch.equal(z_act, act)
        assert cond.num_tokens(P) == P + 1

    def test_dims(self):
        cond = self.make()
        assert cond.num_tokens(P) == P + 2
        assert cond.predictor_dim(D) == D


class TestFeatureConcat:
    def make(self, proprio=True, rep=(2, 3)):
        return FeatureConcat(
            proprio_emb_dim=D_PROPRIO if proprio else 0,
            action_emb_dim=D_ACTION,
            num_proprio_repeat=rep[0],
            num_action_repeat=rep[1],
        )

    def test_round_trip(self):
        cond = self.make()
        visual, prop, act = make_embs()
        z = cond.concat(visual, prop, act)
        assert z.shape == (B, T, P, D + cond.proprio_dim + cond.action_dim)
        z_obs, z_act = cond.separate(z)
        assert torch.equal(z_obs["visual"], visual)
        assert torch.equal(z_obs["proprio"], prop)
        assert torch.equal(z_act, act)

    def test_legacy_slicing_equivalence(self):
        cond = self.make()
        p_dim, a_dim = cond.proprio_dim, cond.action_dim
        z = torch.randn(B, T, P, D + p_dim + a_dim)
        assert torch.equal(cond.visual(z), z[..., : -(p_dim + a_dim)])
        assert torch.equal(cond.proprio(z), z[..., -(p_dim + a_dim) : -a_dim])
        assert torch.equal(cond.visual_proprio(z), z[..., :-a_dim])

    def test_replace_actions_tiles_and_repeats(self):
        cond = self.make()
        visual, prop, act = make_embs()
        z = cond.concat(visual, prop, act)
        new_act = torch.randn(B, T, D_ACTION)
        cond.replace_actions(z, new_act)
        _, z_act = cond.separate(z)
        assert torch.equal(z_act, new_act)
        # every patch carries the same action copy
        z_act_part = z[..., -cond.action_dim :]
        assert torch.equal(z_act_part[:, :, 0], z_act_part[:, :, -1])

    def test_no_proprio(self):
        cond = self.make(proprio=False)
        visual, _, act = make_embs(proprio=False)
        z = cond.concat(visual, None, act)
        assert z.shape == (B, T, P, D + cond.action_dim)
        z_obs, z_act = cond.separate(z)
        assert torch.equal(z_obs["visual"], visual)
        assert z_obs["proprio"] is None
        assert torch.equal(z_act, act)
        assert torch.equal(cond.visual_proprio(z), z[..., : -cond.action_dim])

    def test_dims(self):
        cond = self.make()
        assert cond.num_tokens(P) == P
        assert cond.predictor_dim(D) == D + cond.proprio_dim + cond.action_dim
