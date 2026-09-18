import torch

from wmav.models.world_model import WorldModel, WorldModelConfig

TINY = WorldModelConfig(dim=64, depth=2, heads=4, cond_dim=32, max_frames=8)


def batch(b=2, t=5):
    return torch.randn(b, t, 4, 16, 16), torch.randn(b, t, 7), torch.tensor([0, 1])[:b]


def test_patchify_roundtrip():
    m = WorldModel(TINY)
    z = torch.randn(2, 3, 4, 16, 16)
    p = m.patchify(z)
    assert p.shape == (2, 3, 64, 16)
    torch.testing.assert_close(m.unpatchify(p), z)


def test_forward_shape_and_identity_at_init():
    m = WorldModel(TINY)
    z, a, s = batch()
    out = m(z, a, s)
    assert out.shape == z.shape
    # zero-initialised output head => model starts as "nothing changes"
    torch.testing.assert_close(out, z)


def test_block_causal():
    """Changing frame 3 must not change predictions made from frames 0-2."""
    torch.manual_seed(0)
    m = WorldModel(TINY)
    for p in m.parameters():  # break the zero init so outputs depend on inputs
        torch.nn.init.normal_(p, std=0.05)
    z, a, s = batch()
    out1 = m(z, a, s)
    z2 = z.clone()
    z2[:, 3] += 1.0
    out2 = m(z2, a, s)
    torch.testing.assert_close(out1[:, :3], out2[:, :3])
    assert not torch.allclose(out1[:, 3], out2[:, 3])


def test_actions_change_prediction():
    torch.manual_seed(0)
    m = WorldModel(TINY)
    for p in m.parameters():
        torch.nn.init.normal_(p, std=0.05)
    z, a, s = batch()
    a2 = a.clone()
    a2[:, 1] += 1.0
    out1, out2 = m(z, a, s), m(z, a2, s)
    torch.testing.assert_close(out1[:, 0], out2[:, 0])
    assert not torch.allclose(out1[:, 1], out2[:, 1])


def test_rollout_shape_and_window():
    m = WorldModel(TINY)
    ctx = torch.randn(3, 2, 4, 16, 16)
    acts = torch.randn(3, 1 + 10, 7)  # 1 context transition + 10 future steps > max_frames
    out = m.rollout(ctx, acts, torch.zeros(3, dtype=torch.long))
    assert out.shape == (3, 10, 4, 16, 16)


def test_overfits_single_batch():
    torch.manual_seed(0)
    m = WorldModel(TINY)
    z, a, s = batch(t=4)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    first = None
    for _ in range(150):
        loss = torch.nn.functional.mse_loss(m(z[:, :-1], a[:, :-1], s), z[:, 1:])
        first = first or loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.2 * first
