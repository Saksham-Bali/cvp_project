"""Stage 2: fragility- and reliability-aware densification for gsplat 1.5.3.

`FragilityStrategy` is gsplat's `DefaultStrategy` (original 3DGS adaptive density control, ADC)
with two optional changes, each switchable on its own so the ablation ladder is clean:

  (i)  reliability-weighted statistic (rule "A"): the running mean image-plane gradient that
       decides densification is a WEIGHTED mean over views, w_v = clip((s_v/median s)^gamma),
       s_v = variance of the Laplacian of the view's training image. Only matters when views
       differ in sharpness (the mixed sharp/blurred protocol); on uniform blur it is ~ a no-op,
       which is itself a sanity check.
  (ii) fragility-lowered threshold (rule "B"): per-Gaussian threshold
       tau_i = tau0 * (1 - beta * f_i), f_i = structural fragility of Gaussian i in [0,1]
       (cvp/fragility.py, recomputed every `frag_every` steps from the current Gaussians only).

Rules:  adc | A | B | Bminus | Brand | AB
  Bminus  "flat-first": f_i = flatness = 1 - rank(surface variation) (the converse hypothesis)
  Brand   control: the same f values randomly shuffled across Gaussians: the same threshold
          distribution as B, but in random places (the final count can still differ from B's, since it
          depends on how f correlates with the gradients; always report the count). If B does not beat
          Brand, the gain of B is "more Gaussians", not "Gaussians in the right place".

Everything else (clone vs split, pruning, refine window) is unchanged. The opacity reset that
gsplat 1.5.3 never performs (operator-precedence bug in default.py) is done by the trainer
(cvp/gs_train.py), for every rule alike.

Instrumentation for H1 (does blur suppress the densification signal?): `self.stats` accumulates
the mean per-visible-Gaussian gradient norm separately for sharp and blurred training views.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np
import torch
from gsplat.strategy import DefaultStrategy

from .fragility import fragility

RULES = ("adc", "A", "B", "Bminus", "Brand", "AB")


@dataclass
class FragilityStrategy(DefaultStrategy):
    rule: str = "adc"
    beta: float = 0.5                  # threshold reduction strength for B / Bminus / Brand
    q_gate: Optional[float] = None     # if set: only Gaussians with f >= q_gate get the lower threshold
    frag_every: int = 500              # refresh fragility every N steps inside the refine window
    frag_k: int = 16
    frag_seed: int = 0
    stats: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        assert self.rule in RULES, f"unknown rule {self.rule}; choose from {RULES}"
        self._rng = np.random.default_rng(self.frag_seed)
        self.stats = {"grad_sum": {}, "grad_n": {}, "n_frag_updates": 0, "frag_seconds": 0.0,
                      "grow_log": []}

    @property
    def uses_fragility(self) -> bool:
        return self.rule in ("B", "Bminus", "Brand", "AB")

    @property
    def uses_view_weights(self) -> bool:
        return self.rule in ("A", "AB")

    # ------------------------------------------------------------------ fragility
    @torch.no_grad()
    def refresh_fragility(self, params, state: Dict[str, Any]):
        import time
        t = time.time()
        means = params["means"].detach().float().cpu().numpy()
        opa = torch.sigmoid(params["opacities"].detach().flatten()).float().cpu().numpy()
        f, sv_rank = fragility(means, opa, k=self.frag_k)
        if self.rule == "Bminus":
            f = 1.0 - sv_rank
        elif self.rule == "Brand":
            f = self._rng.permutation(f)
        dev = params["means"].device
        state["frag"] = torch.from_numpy(np.ascontiguousarray(f, dtype=np.float32)).to(dev)
        self.stats["n_frag_updates"] += 1
        self.stats["frag_seconds"] += time.time() - t

    # ------------------------------------------------------------------ gsplat hooks
    def step_post_backward(self, params, optimizers, state, step, info, packed: bool = False):
        if (self.uses_fragility and self.refine_start_iter <= step < self.refine_stop_iter
                and (state.get("frag") is None or step % self.frag_every == 0)):
            self.refresh_fragility(params, state)
        n_before = len(params["means"])
        super().step_post_backward(params, optimizers, state, step, info, packed=packed)
        if (step > self.refine_start_iter and step < self.refine_stop_iter
                and step % self.refine_every == 0):
            self.stats["grow_log"].append((int(step), int(n_before), int(len(params["means"]))))

    def _update_state(self, params, state, info, packed: bool = False):
        for key in ["width", "height", "n_cameras", "radii", self.key_for_gradient]:
            assert key in info, f"{key} is required but missing."
        g = info[self.key_for_gradient]
        grads = (g.absgrad if self.absgrad else g.grad).clone()
        grads[..., 0] *= info["width"] / 2.0 * info["n_cameras"]
        grads[..., 1] *= info["height"] / 2.0 * info["n_cameras"]
        n = len(params["means"])
        if state["grad2d"] is None:
            state["grad2d"] = torch.zeros(n, device=grads.device)
        if state["count"] is None:
            state["count"] = torch.zeros(n, device=grads.device)
        if self.refine_scale2d_stop_iter > 0 and state.get("radii") is None:
            state["radii"] = torch.zeros(n, device=grads.device)
        if packed:
            gs_ids = info["gaussian_ids"]
            radii = info["radii"].max(dim=-1).values
        else:
            sel = (info["radii"] > 0.0).all(dim=-1)            # [C, N]
            gs_ids = torch.where(sel)[1]
            grads = grads[sel]
            radii = info["radii"][sel].max(dim=-1).values
        norms = grads.norm(dim=-1)
        w = float(info.get("view_w", 1.0)) if self.uses_view_weights else 1.0
        state["grad2d"].index_add_(0, gs_ids, w * norms)
        state["count"].index_add_(0, gs_ids, torch.full_like(norms, w))
        if self.refine_scale2d_stop_iter > 0:
            state["radii"][gs_ids] = torch.maximum(
                state["radii"][gs_ids], radii / float(max(info["width"], info["height"])))
        kind = info.get("view_kind")
        if kind is not None and len(norms):
            self.stats["grad_sum"][kind] = self.stats["grad_sum"].get(kind, 0.0) + float(norms.mean())
            self.stats["grad_n"][kind] = self.stats["grad_n"].get(kind, 0) + 1

    @torch.no_grad()
    def _grow_gs(self, params, optimizers, state, step):
        if self.rule == "adc":
            return super()._grow_gs(params, optimizers, state, step)      # exactly gsplat's default
        f = state.get("frag") if self.uses_fragility else None
        if self.uses_fragility and (f is None or len(f) != len(params["means"])):   # should not happen
            f = None
        if f is None:
            tau = self.grow_grad2d                                         # rule A, or fallback
        else:
            mod = f if self.q_gate is None else (f >= self.q_gate).float()
            tau = self.grow_grad2d * (1.0 - self.beta * mod)
        # DefaultStrategy._grow_gs with a per-Gaussian threshold (the rest is copied unchanged)
        from gsplat.strategy.ops import duplicate, split
        count = state["count"]
        grads = state["grad2d"] / (count.clamp_min(1e-8) if self.uses_view_weights else count.clamp_min(1))
        device = grads.device
        is_grad_high = grads > tau
        is_small = (torch.exp(params["scales"]).max(dim=-1).values
                    <= self.grow_scale3d * state["scene_scale"])
        is_dupli = is_grad_high & is_small
        n_dupli = int(is_dupli.sum().item())
        is_split = is_grad_high & ~is_small
        if step < self.refine_scale2d_stop_iter:
            is_split |= state["radii"] > self.grow_scale2d
        n_split = int(is_split.sum().item())
        if n_dupli > 0:
            duplicate(params=params, optimizers=optimizers, state=state, mask=is_dupli)
        is_split = torch.cat([is_split, torch.zeros(n_dupli, dtype=torch.bool, device=device)])
        if n_split > 0:
            split(params=params, optimizers=optimizers, state=state, mask=is_split,
                  revised_opacity=self.revised_opacity)
        return n_dupli, n_split

    def summary(self) -> dict:
        s = self.stats
        mean_grad = {k: s["grad_sum"][k] / max(s["grad_n"][k], 1) for k in s["grad_sum"]}
        return {"rule": self.rule, "beta": self.beta, "q_gate": self.q_gate, "grow_grad2d": self.grow_grad2d,
                "absgrad": self.absgrad, "mean_grad_by_view_kind": mean_grad,
                "n_frag_updates": s["n_frag_updates"], "frag_seconds": s["frag_seconds"],
                "grow_log": s["grow_log"][::5]}


# ---------------------------------------------------------------------------- view weights
def laplacian_variance(img: np.ndarray) -> float:
    """Variance of the Laplacian of a grey image in [0,1] (standard no-reference sharpness score)."""
    g = img.mean(-1) if img.ndim == 3 else img
    lap = (-4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:])
    return float(lap.var())


def view_weights(sharpness: np.ndarray, gamma: float = 1.0, w_min: float = 0.05,
                 w_max: float = 4.0) -> np.ndarray:
    s = np.asarray(sharpness, dtype=np.float64)
    return np.clip((s / np.median(s)) ** gamma, w_min, w_max)
