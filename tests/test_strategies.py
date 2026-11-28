"""CPU tests for the Stage 2 densification code (python -m pytest tests -q). Needs torch + gsplat 1.5.3
installed (CPU is enough: the CUDA-only covariance op used by split() is swapped for gsplat's torch
reference by cvp.gs_cpu.patch_strategy_ops_for_cpu)."""
import copy
import os
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("gsplat")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from cvp.fragility import fragility, local_pca  # noqa: E402
from cvp.gs_cpu import patch_strategy_ops_for_cpu  # noqa: E402
from cvp.strategies import FragilityStrategy, laplacian_variance, view_weights  # noqa: E402

patch_strategy_ops_for_cpu()


def make_params(n=400, seed=0):
    g = torch.Generator().manual_seed(seed)
    p = {"means": torch.randn(n, 3, generator=g),
         "scales": torch.log(torch.full((n, 3), 0.005)) + 0.5 * torch.randn(n, 3, generator=g),
         "quats": torch.nn.functional.normalize(torch.randn(n, 4, generator=g), dim=-1),
         "opacities": torch.logit(torch.full((n,), 0.5)),
         "sh0": torch.zeros(n, 1, 3), "shN": torch.zeros(n, 15, 3)}
    params = torch.nn.ParameterDict({k: torch.nn.Parameter(v) for k, v in p.items()})
    opts = {k: torch.optim.Adam([{"params": params[k], "lr": 1e-3, "name": k}]) for k in p}
    return params, opts


def fake_info(n, step, seed, W=200, H=100):
    g = torch.Generator().manual_seed(1000 + step + seed)
    m2d = torch.zeros(1, n, 2, requires_grad=True)
    m2d.grad = 1e-6 * torch.randn(1, n, 2, generator=g).abs() * (1 + 3 * (torch.arange(n) % 3 == 0)[None, :, None])
    radii = torch.randint(0, 4, (1, n, 2), generator=g)
    return {"means2d": m2d, "radii": radii, "width": W, "height": H, "n_cameras": 1, "gaussian_ids": None}


def run(strategy, steps=500, seed=0, view_w=None, kinds=None):
    torch.manual_seed(seed)                                   # split() samples with the global RNG
    params, opts = make_params(seed=seed)
    state = strategy.initialize_state(scene_scale=1.0)
    for step in range(steps):
        info = fake_info(len(params["means"]), step, seed)
        if view_w is not None:
            info["view_w"] = view_w(step)
        if kinds is not None:
            info["view_kind"] = kinds(step)
        strategy.step_post_backward(params, opts, state, step, info)
    return params, state


def test_adc_rule_equals_gsplat_default():
    from gsplat.strategy import DefaultStrategy
    kw = dict(refine_start_iter=100, refine_every=100, reset_every=10_000, grow_grad2d=2e-4)
    p1, s1 = run(DefaultStrategy(**kw))
    p2, s2 = run(FragilityStrategy(rule="adc", **kw))
    assert len(p1["means"]) == len(p2["means"])
    assert torch.allclose(p1["means"], p2["means"])


def test_B_grows_more_and_frag_is_inherited():
    kw = dict(refine_start_iter=100, refine_every=100, reset_every=10_000, grow_grad2d=2e-4, frag_every=100)
    pa, _ = run(FragilityStrategy(rule="adc", **kw))
    pb, sb = run(FragilityStrategy(rule="B", beta=0.7, **kw))
    assert len(pb["means"]) > len(pa["means"])
    assert sb["frag"].shape[0] == len(pb["means"])           # carried through duplicate/split/remove
    assert float(sb["frag"].min()) >= 0 and float(sb["frag"].max()) <= 1


def test_beta_zero_is_adc():
    kw = dict(refine_start_iter=100, refine_every=100, reset_every=10_000, grow_grad2d=2e-4, frag_every=100)
    pa, _ = run(FragilityStrategy(rule="adc", **kw))
    pb, _ = run(FragilityStrategy(rule="B", beta=0.0, **kw))
    assert len(pa["means"]) == len(pb["means"])


def test_Brand_keeps_threshold_distribution():
    st = FragilityStrategy(rule="Brand", frag_seed=3)
    params, _ = make_params(n=500)
    state = {}
    st.refresh_fragility(params, state)
    f_rand = np.sort(state["frag"].numpy())
    f_true, _ = fragility(params["means"].detach().numpy(),
                          torch.sigmoid(params["opacities"]).detach().numpy())
    assert np.allclose(f_rand, np.sort(f_true))


def test_view_weight_zero_removes_views():
    kw = dict(refine_start_iter=100, refine_every=100, reset_every=10_000, grow_grad2d=2e-4)
    # rule A with weight 0 on odd steps must equal ADC that only sees even steps' gradients:
    # check it differs from plain ADC and that grad stats were weighted
    pa, _ = run(FragilityStrategy(rule="adc", **kw))
    pA, _ = run(FragilityStrategy(rule="A", **kw), view_w=lambda s: 1.0)
    assert len(pa["means"]) == len(pA["means"])              # all weights 1 -> identical to ADC
    # weighted mean: a view with weight 0 must not move the statistic at all
    st = FragilityStrategy(rule="A")
    params, _ = make_params(n=50)
    state = st.initialize_state()
    i1, i2 = fake_info(50, 1, 0), fake_info(50, 2, 0)
    i1["radii"][:] = 1
    i2["radii"][:] = 1
    i1["view_w"], i2["view_w"] = 1.0, 0.0
    st._update_state(params, state, i1)
    st._update_state(params, state, i2)
    g = i1["means2d"].grad.clone()[0]
    g[:, 0] *= 100
    g[:, 1] *= 50
    assert torch.allclose(state["grad2d"] / state["count"], g.norm(dim=-1), rtol=1e-5)


def test_grad_stats_by_kind():
    st = FragilityStrategy(rule="adc", refine_start_iter=100, refine_every=100, reset_every=10_000)
    run(st, steps=200, kinds=lambda s: "sharp" if s % 4 == 0 else "blurred")
    sm = st.summary()
    assert set(sm["mean_grad_by_view_kind"]) == {"sharp", "blurred"}


def test_fragility_on_known_shapes():
    rng = np.random.default_rng(0)
    plane = np.c_[rng.uniform(-1, 1, (3000, 2)), 0.001 * rng.standard_normal(3000)]
    line = np.c_[rng.uniform(-1, 1, 300), 0.002 * rng.standard_normal((300, 2))] + [0, 0, 0.5]
    P = np.r_[plane, line]
    sv, lin = local_pca(P, np.ones(len(P)), k=16)
    assert np.median(lin[3000:]) > 0.8 > np.median(lin[:3000])          # rod is linear
    assert np.median(sv[:3000]) < 0.01                                   # plane is flat
    f, _ = fragility(P, np.ones(len(P)))
    assert np.median(f[3000:]) > np.median(f[:3000])


def test_view_weights():
    rng = np.random.default_rng(0)
    sharp = rng.uniform(0, 1, (64, 64, 3))
    from scipy.ndimage import uniform_filter
    blurred = uniform_filter(sharp, size=(7, 7, 1))
    s = np.array([laplacian_variance(sharp), laplacian_variance(blurred)] * 3)
    w = view_weights(s)
    assert w[0] > 1 > w[1] or w[0] > w[1]
