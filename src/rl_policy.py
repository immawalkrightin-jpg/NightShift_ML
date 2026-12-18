"""Shared RL observation encoder, legal action masking, and CPU Dueling Double-DQN policy bank."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

RL_ACTIONS = ("advance", "hold", "reroute", "feint", "retreat")
ACTION_TO_IDX = {a: i for i, a in enumerate(RL_ACTIONS)}
RL_UNITS = ("UNIT-01", "UNIT-03", "UNIT-04")
UNIT_SLUGS = {"UNIT-01": "freddy", "UNIT-03": "lefty", "UNIT-04": "mangle"}

RL_FEATURES = (
    "power_pct_norm",
    "tick_progress",
    "route_progress",
    "at_door",
    "target_door_closed",
    "other_doors_closed_frac",
    "watched_on_cctv",
    "cctv_active",
    "snare_on_route",
    "snare_on_alt_route",
    "feint_used",
    "route_pick_norm",
    "noise_aggression_norm",
    "power_drain_norm",
)
OBS_DIM = len(RL_FEATURES)
ACT_DIM = len(RL_ACTIONS)


class AnimatronicQNet(nn.Module):
    """Compact Dueling MLP Q-network (~5.4K params, <0.2ms CPU inference, 0 MB VRAM)."""

    def __init__(self, obs_dim: int = OBS_DIM, act_dim: int = ACT_DIM, hidden: int = 64):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.hidden = hidden
        self.trunk = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.val = nn.Sequential(nn.Linear(hidden, 32), nn.ReLU(), nn.Linear(32, 1))
        self.adv = nn.Sequential(nn.Linear(hidden, 32), nn.ReLU(), nn.Linear(32, act_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.trunk(x)
        v = self.val(h)
        a = self.adv(h)
        return v + (a - a.mean(dim=-1, keepdim=True))


def _door_closed(sec_ctx: dict, side: str) -> bool:
    return bool(sec_ctx.get(f"{side}_door_closed", False))


def extract_rl_obs(u: dict, sec_ctx: dict, tick: int) -> np.ndarray:
    """Build the 14-feature observation vector shared identically between training and live play."""
    route = u["route"]
    r_idx = int(u["route_idx"])
    cur_loc = route[r_idx]
    at_door = 1.0 if (u["phase"] == "at_door" or r_idx >= len(route) - 1) else 0.0
    target_closed = 1.0 if _door_closed(sec_ctx, u["door"]) else 0.0
    total_closed = (
        int(_door_closed(sec_ctx, "left"))
        + int(_door_closed(sec_ctx, "right"))
        + int(_door_closed(sec_ctx, "vent"))
    )
    other_closed = max(0, total_closed - int(target_closed)) / 2.0
    cctv_on = sec_ctx.get("active_view") == "cctv"
    watched = 1.0 if (cctv_on and sec_ctx.get("active_cam") == cur_loc) else 0.0
    snare = sec_ctx.get("vent_snare")
    snare_on_route = 1.0 if (snare and snare in route[r_idx + 1:]) else 0.0
    routes = u.get("routes") or [(route, u["door"])]
    snare_on_alt = 0.0
    if snare and len(routes) > 1:
        alt_idx = (int(u.get("route_pick", 0)) + 1) % len(routes)
        alt_route = routes[alt_idx][0]
        if snare in alt_route:
            snare_on_alt = 1.0
    route_pick_norm = (
        float(u.get("route_pick", 0)) / float(len(routes) - 1) if len(routes) > 1 else 0.0
    )
    obs = np.array(
        [
            float(np.clip(sec_ctx.get("power_pct", 100.0) / 100.0, 0.0, 1.0)),
            float(np.clip(tick / 36.0, 0.0, 1.0)),
            float(r_idx / max(1, len(route) - 1)),
            at_door,
            target_closed,
            float(np.clip(other_closed, 0.0, 1.0)),
            watched,
            1.0 if cctv_on else 0.0,
            snare_on_route,
            snare_on_alt,
            1.0 if u.get("feint_used", False) else 0.0,
            route_pick_norm,
            float(np.clip(sec_ctx.get("noise_aggression", 0.0) / 2.5, 0.0, 1.0)),
            float(np.clip(sec_ctx.get("power_drain_per_tick", 0.45) / 2.8, 0.0, 1.0)),
        ],
        dtype=np.float32,
    )
    return obs


def legal_action_mask(u: dict, sec_ctx: dict) -> np.ndarray:
    """Boolean mask over RL_ACTIONS preventing illegal or infinite-stall actions."""
    mask = np.zeros(ACT_DIM, dtype=bool)
    if u["phase"] == "walking":
        mask[ACTION_TO_IDX["advance"]] = True
        return mask
    route = u["route"]
    r_idx = int(u["route_idx"])
    at_door = u["phase"] == "at_door" or r_idx >= len(route) - 1
    if at_door:
        closed = _door_closed(sec_ctx, u["door"]) and not bool(sec_ctx.get("power_outage", False))
        if closed:
            if not u.get("feint_used", False):
                mask[ACTION_TO_IDX["feint"]] = True
            mask[ACTION_TO_IDX["retreat"]] = True
        else:
            mask[ACTION_TO_IDX["advance"]] = True
        return mask

    snare = sec_ctx.get("vent_snare")
    nxt = route[r_idx + 1] if r_idx < len(route) - 1 else None
    routes = u.get("routes") or [(route, u["door"])]
    if nxt is not None and nxt != snare:
        mask[ACTION_TO_IDX["advance"]] = True
    if int(u.get("hold_streak", 0)) < 2:
        mask[ACTION_TO_IDX["hold"]] = True
    if len(routes) > 1 and (r_idx == 0 or (nxt is not None and nxt == snare)):
        mask[ACTION_TO_IDX["reroute"]] = True
    if not mask.any():
        mask[ACTION_TO_IDX["hold"]] = True
    return mask


class RLPolicyBank:
    """Loads trained per-animatronic CPU DQN checkpoints for live game inference."""

    def __init__(self, rl_dir: str | Path):
        self.rl_dir = Path(rl_dir)
        self.nets: dict[str, AnimatronicQNet] = {}
        self.schema: dict = {}
        self.metadata: dict = {}
        self._load()

    def _load(self):
        schema_p = self.rl_dir / "schema.json"
        meta_p = self.rl_dir / "metadata.json"
        if schema_p.exists():
            self.schema = json.loads(schema_p.read_text(encoding="utf-8"))
        if meta_p.exists():
            self.metadata = json.loads(meta_p.read_text(encoding="utf-8"))
        for uid, slug in UNIT_SLUGS.items():
            ckpt_p = self.rl_dir / f"{slug}_dqn.pt"
            if not ckpt_p.exists():
                continue
            ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=True)
            net = AnimatronicQNet(
                obs_dim=int(ckpt.get("obs_dim", OBS_DIM)),
                act_dim=int(ckpt.get("act_dim", ACT_DIM)),
                hidden=int(ckpt.get("hidden", 64)),
            )
            net.load_state_dict(ckpt["state_dict"])
            net.eval()
            self.nets[uid] = net

    @property
    def loaded_units(self) -> list[str]:
        return sorted(self.nets.keys())

    def has_policy(self, unit_id: str) -> bool:
        return unit_id in self.nets

    def act(self, unit_id: str, u: dict, sec_ctx: dict, tick: int) -> tuple[str, dict[str, float], float]:
        """Run masked greedy Q-selection on CPU; returns (action_name, legal_q_values, latency_ms)."""
        t0 = time.perf_counter()
        obs = extract_rl_obs(u, sec_ctx, tick)
        mask = legal_action_mask(u, sec_ctx)
        net = self.nets[unit_id]
        with torch.no_grad():
            q = net(torch.from_numpy(obs).unsqueeze(0))[0].numpy()
        masked_q = np.where(mask, q, -1e9)
        best_idx = int(np.argmax(masked_q))
        q_dict = {RL_ACTIONS[i]: round(float(q[i]), 3) for i in range(ACT_DIM) if mask[i]}
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return RL_ACTIONS[best_idx], q_dict, latency_ms
