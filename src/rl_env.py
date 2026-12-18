"""Fast headless NightShift RL environment with 4 simulated night-guard archetypes."""
from __future__ import annotations

import numpy as np

if __package__:
    from .rl_policy import ACT_DIM, ACTION_TO_IDX, RL_ACTIONS, extract_rl_obs, legal_action_mask
else:
    from rl_policy import ACT_DIM, ACTION_TO_IDX, RL_ACTIONS, extract_rl_obs, legal_action_mask

GUARD_ARCHETYPES = ("balanced_guard", "door_camper", "cam_watcher", "snare_specialist")
SNARE_SLOTS = ("VENT_02", "VENT_03", "VENT_04")
MAX_TICKS = 36

UNIT_SPECS = {
    "UNIT-01": {
        "name": "Freddy Fazbear",
        "dwell_ticks": 2.0,
        "walk_ticks": 1,
        "routes": [
            (["CAM_03", "CAM_08", "CAM_05", "CAM_02", "RIGHT_DOOR"], "right"),
        ],
    },
    "UNIT-03": {
        "name": "Lefty",
        "dwell_ticks": 2.0,
        "walk_ticks": 1,
        "routes": [
            (["CAM_07", "CAM_02", "RIGHT_DOOR"], "right"),
            (["CAM_07", "VENT_03", "VENT_02", "VENT_01", "FRONT_VENT"], "vent"),
        ],
    },
    "UNIT-04": {
        "name": "Mangle",
        "dwell_ticks": 2.0,
        "walk_ticks": 1,
        "routes": [
            (["CAM_06", "VENT_03", "VENT_04", "VENT_02", "VENT_01", "FRONT_VENT"], "vent"),
            (["CAM_06", "VENT_05", "SIDE_VENT"], "vent"),
        ],
    },
}


class NightShiftRLEnv:
    """Single-agent MDP wrapping NightShift security physics against simulated guard styles."""

    def __init__(self, unit_id: str, seed: int = 42):
        if unit_id not in UNIT_SPECS:
            raise ValueError(f"Unsupported RL unit_id: {unit_id}")
        self.unit_id = unit_id
        self.spec = UNIT_SPECS[unit_id]
        self.rng = np.random.default_rng(seed)
        self.guard_type = "balanced_guard"
        self.tick = 0
        self.power_pct = 100.0
        self.power_outage = False
        self.left_door_closed = False
        self.right_door_closed = False
        self.vent_door_closed = False
        self.active_view = "office"
        self.active_cam = "CAM_01"
        self.vent_snare: str | None = None
        self.noise_aggression = 0.0
        self.other_door_pressure = 0
        self.prelock_right_ticks = 0
        self.guard_hold_door_ticks = 0
        self.u: dict = {}
        self.reset()

    def _power_drain(self) -> float:
        return (
            0.45
            + (0.65 if self.left_door_closed else 0.0)
            + (0.65 if self.right_door_closed else 0.0)
            + (0.65 if self.vent_door_closed else 0.0)
            + (0.25 if self.active_view == "cctv" else 0.0)
            + (0.15 if self.vent_snare else 0.0)
        )

    def sec_ctx(self) -> dict:
        return {
            "power_pct": self.power_pct,
            "power_outage": self.power_outage,
            "left_door_closed": self.left_door_closed,
            "right_door_closed": self.right_door_closed,
            "vent_door_closed": self.vent_door_closed,
            "active_view": self.active_view,
            "active_cam": self.active_cam,
            "vent_snare": self.vent_snare,
            "noise_aggression": self.noise_aggression,
            "power_drain_per_tick": self._power_drain(),
        }

    def reset(self, guard_type: str | None = None, seed: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.guard_type = guard_type or str(self.rng.choice(GUARD_ARCHETYPES))
        self.tick = 0
        # Start with realistic shift power variation (60%..100%) so policies learn both early and late power states
        self.power_pct = float(self.rng.uniform(55.0, 100.0))
        self.power_outage = False
        self.left_door_closed = False
        self.right_door_closed = False
        self.vent_door_closed = False
        self.active_view = "office"
        self.active_cam = "CAM_01"
        self.vent_snare = None
        self.noise_aggression = float(self.rng.uniform(0.0, 0.8))
        self.other_door_pressure = 0
        self.prelock_right_ticks = 0
        self.guard_hold_door_ticks = 0

        routes = self.spec["routes"]
        pick = int(self.rng.integers(0, len(routes)))
        route, door = routes[pick]
        self.u = {
            "unit_id": self.unit_id,
            "routes": routes,
            "route_pick": pick,
            "route": list(route),
            "door": door,
            "route_idx": 0,
            "phase": "observing",
            "dwell_ticks": self.spec["dwell_ticks"],
            "observe_left": 0.0,
            "walk_ticks": self.spec["walk_ticks"],
            "walk_left": 0,
            "ticks_at_door": 0,
            "feint_used": False,
            "hold_streak": 0,
        }
        self._simulate_guard_step(first_tick=True)
        return self.obs(), self.legal_mask()

    def obs(self) -> np.ndarray:
        return extract_rl_obs(self.u, self.sec_ctx(), self.tick)

    def legal_mask(self) -> np.ndarray:
        return legal_action_mask(self.u, self.sec_ctx())

    def _loc(self) -> str:
        return self.u["route"][self.u["route_idx"]]

    def _simulate_guard_step(self, first_tick: bool = False):
        """Simulate realistic human night-guard actions matching the sampled guard archetype."""
        if self.power_outage:
            self.left_door_closed = self.right_door_closed = self.vent_door_closed = False
            self.active_view = "office"
            self.vent_snare = None
            return

        loc = self._loc()
        at_door = self.u["phase"] == "at_door" or self.u["route_idx"] == len(self.u["route"]) - 1
        near_door = self.u["route_idx"] == len(self.u["route"]) - 2
        g = self.guard_type
        r = self.rng

        # Background other-animatronic pressure occasionally forces the guard to shut Left Door
        if r.random() < (0.34 if g == "door_camper" else 0.22):
            self.other_door_pressure = int(r.integers(1, 3))
        elif self.other_door_pressure > 0:
            self.other_door_pressure -= 1
        self.left_door_closed = self.other_door_pressure > 0 and self.power_pct > 10.0

        # CCTV camera behavior
        if g == "cam_watcher":
            self.active_view = "cctv" if r.random() < 0.72 else "office"
            if self.active_view == "cctv":
                self.active_cam = loc if r.random() < 0.58 else str(r.choice(["CAM_01", "CAM_02", "VENT_01", "VENT_05"]))
        elif g == "snare_specialist":
            self.active_view = "cctv" if r.random() < 0.55 else "office"
            if self.active_view == "cctv":
                self.active_cam = str(r.choice(["VENT_01", "VENT_02", "VENT_03", "VENT_05", "CAM_02"]))
        elif g == "door_camper":
            self.active_view = "cctv" if r.random() < 0.25 else "office"
            if self.active_view == "cctv":
                self.active_cam = loc if r.random() < 0.35 else "CAM_02"
        else:  # balanced_guard
            self.active_view = "cctv" if r.random() < 0.45 else "office"
            if self.active_view == "cctv":
                self.active_cam = loc if r.random() < 0.40 else str(r.choice(["CAM_01", "CAM_02", "CAM_03", "VENT_01"]))

        # Vent snare placement
        if first_tick or r.random() < (0.30 if g == "snare_specialist" else 0.14):
            if g == "snare_specialist":
                self.vent_snare = str(r.choice(SNARE_SLOTS))
            elif g == "balanced_guard":
                self.vent_snare = str(r.choice(SNARE_SLOTS)) if r.random() < 0.55 else None
            elif g == "cam_watcher":
                self.vent_snare = "VENT_03" if r.random() < 0.35 else None
            else:
                self.vent_snare = "VENT_02" if r.random() < 0.20 else None

        # Door closing logic for Right Door & Vent Door
        if self.prelock_right_ticks > 0:
            self.prelock_right_ticks -= 1
            self.right_door_closed = True
        else:
            if g == "door_camper":
                # Camps right door proactively when unit is near or at door, or randomly on nerves
                self.right_door_closed = (
                    (self.u["door"] == "right" and (at_door or near_door))
                    or (r.random() < 0.45 and self.power_pct > 25.0)
                )
                self.vent_door_closed = (
                    (self.u["door"] == "vent" and (at_door or near_door))
                    or (r.random() < 0.30 and self.power_pct > 25.0)
                )
            elif g == "snare_specialist":
                # Relies heavily on Right Door + Vent Snares, slower to seal Vent Door if Side Duct surprises them
                self.right_door_closed = (
                    (self.u["door"] == "right" and (at_door or (near_door and r.random() < 0.65)))
                    or (r.random() < 0.35 and self.power_pct > 20.0)
                )
                vent_react = 0.48 if loc == "SIDE_VENT" else 0.78
                self.vent_door_closed = (self.u["door"] == "vent" and at_door and r.random() < vent_react)
            elif g == "cam_watcher":
                # Reacts fast if they saw the unit on cam, slower if caught off-guard
                detect = 0.85 if self.active_cam in (loc, "CAM_02", "VENT_01", "VENT_05") else 0.55
                self.right_door_closed = (self.u["door"] == "right" and at_door and r.random() < detect)
                self.vent_door_closed = (self.u["door"] == "vent" and at_door and r.random() < detect)
            else:  # balanced_guard
                # Saves power when low; if unit feints, 45% chance guard re-opens door thinking it left!
                if at_door and self.u["feint_used"]:
                    reopen_prob = 0.55 if self.power_pct < 55.0 else 0.38
                    keep_shut = r.random() > reopen_prob
                else:
                    react = 0.82 if self.power_pct > 30.0 else 0.62
                    keep_shut = (at_door and r.random() < react) or (near_door and r.random() < 0.25)
                self.right_door_closed = self.u["door"] == "right" and keep_shut
                self.vent_door_closed = self.u["door"] == "vent" and keep_shut

        # Noise variation from office mic / fan
        self.noise_aggression = float(np.clip(self.noise_aggression + r.uniform(-0.25, 0.28), 0.0, 2.2))

    def step(self, action_idx: int) -> tuple[np.ndarray, np.ndarray, float, bool, dict]:
        """Advance 1 decision step (1 simulation tick) with exact security physics."""
        mask = self.legal_mask()
        if not mask[action_idx]:
            action_idx = int(np.argmax(mask))
        action = RL_ACTIONS[action_idx]

        self.tick += 1
        prev_power = self.power_pct
        drain = self._power_drain()
        self.power_pct = max(0.0, self.power_pct - drain)
        power_burned = prev_power - self.power_pct
        reward = -0.08 + 0.25 * power_burned
        info = {"action": action, "outcome": "ongoing", "power_burned": power_burned, "guard": self.guard_type}

        if self.power_pct <= 0.0:
            self.power_outage = True
            self.left_door_closed = self.right_door_closed = self.vent_door_closed = False
            # Blackout is a decisive animatronic victory!
            reward += 12.0 + 2.0 * max(0.0, 1.0 - self.tick / MAX_TICKS)
            info["outcome"] = "power_outage"
            return self.obs(), self.legal_mask(), float(reward), True, info

        u = self.u
        loc = self._loc()
        at_door = u["phase"] == "at_door" or u["route_idx"] >= len(u["route"]) - 1
        target_closed = bool(getattr(self, f"{u['door']}_door_closed"))

        if at_door:
            u["hold_streak"] = 0
            if target_closed:
                if action == "feint":
                    u["feint_used"] = True
                    # Extra battery drain reward when pressuring a low-power or multi-door guard
                    other_closed = int(self.left_door_closed) + int(self.right_door_closed) + int(self.vent_door_closed) - 1
                    if self.power_pct < 65.0 or other_closed >= 1:
                        reward += 0.65
                    else:
                        reward += 0.05
                    # Next tick guard might reopen early thinking threat retreated!
                    info["event"] = "door_feint"
                else:  # retreat
                    u["feint_used"] = False
                    u["route_pick"] = (u["route_pick"] + 1) % len(u["routes"])
                    nxt_route, nxt_door = u["routes"][u["route_pick"]]
                    u["route"], u["door"] = list(nxt_route), nxt_door
                    retreat_idx = 1 if len(u["route"]) > 2 and self.unit_id == "UNIT-01" else 0
                    u.update(route_idx=retreat_idx, phase="observing", walk_left=0, ticks_at_door=0)
                    # Slight bonus for smart retreat when door was heavily camped at high power
                    if self.power_pct > 75.0:
                        reward += 0.25
                    info["event"] = "door_retreat"
            else:
                # Door is OPEN! Immediate breach if already alerted or fast follow-up
                if u["ticks_at_door"] >= 1 or u["feint_used"]:
                    reward += 13.0 + 2.0 * max(0.0, 1.0 - self.tick / MAX_TICKS)
                    info["outcome"] = "security_breach"
                    return self.obs(), self.legal_mask(), float(reward), True, info
                u["ticks_at_door"] = 1
                reward += 1.2
                info["event"] = "doorway_alert"
        elif u["phase"] == "walking":
            u["walk_left"] -= 1
            if u["walk_left"] <= 0:
                u["route_idx"] += 1
                u["feint_used"] = False
                u["hold_streak"] = 0
                if u["route_idx"] >= len(u["route"]) - 1:
                    u["phase"] = "at_door"
                    reward += 0.9
                else:
                    u["phase"] = "observing"
                    reward += 0.25
        else:  # observing along route
            if action == "hold":
                u["hold_streak"] = int(u.get("hold_streak", 0)) + 1
                # Freddy holding while watched drains camera attention without triggering prelock
                if self.active_view == "cctv" and self.active_cam == loc:
                    reward += 0.30
                else:
                    reward -= 0.15
                info["event"] = "hold"
            elif action == "reroute":
                u["hold_streak"] = 0
                nxt = u["route"][u["route_idx"] + 1] if u["route_idx"] < len(u["route"]) - 1 else None
                hit_snare = nxt is not None and nxt == self.vent_snare
                if hit_snare:
                    reward -= 1.5
                # Switch to alternate route
                u["route_pick"] = (u["route_pick"] + 1) % len(u["routes"])
                nxt_route, nxt_door = u["routes"][u["route_pick"]]
                u["route"], u["door"] = list(nxt_route), nxt_door
                u["route_idx"] = 0
                u["feint_used"] = False
                # Small immediate advance along newly picked route if unblocked and not bounced by snare
                new_nxt = u["route"][1] if len(u["route"]) > 1 else None
                if not hit_snare and new_nxt != self.vent_snare:
                    u["phase"] = "walking"
                    u["walk_left"] = u["walk_ticks"]
                    # Reward avoiding a snare ahead on the old route
                    reward += 0.35
                else:
                    u["phase"] = "observing"
                    if new_nxt == self.vent_snare:
                        reward -= 0.8
                info["event"] = "reroute"
            else:  # advance
                u["hold_streak"] = 0
                nxt = u["route"][u["route_idx"] + 1]
                if nxt == self.vent_snare:
                    # Bounced back by snare!
                    reward -= 1.5
                    u["route_idx"] = 0
                    u["phase"] = "observing"
                    info["event"] = "snare_block"
                else:
                    # If Freddy advances right in front of an active CCTV watcher, guard spots him and pre-locks Right Door
                    if self.unit_id == "UNIT-01" and self.active_view == "cctv" and self.active_cam == loc:
                        self.prelock_right_ticks = 2
                        reward -= 0.55
                    u["phase"] = "walking"
                    u["walk_left"] = u["walk_ticks"]
                    reward += 0.20
                    info["event"] = "advance"

        done = self.tick >= MAX_TICKS
        if done:
            reward -= 4.0
            info["outcome"] = "survived"
        else:
            self._simulate_guard_step()
        return self.obs(), self.legal_mask(), float(reward), done, info


def heuristic_policy_action(unit_id: str, u: dict, sec_ctx: dict, tick: int) -> int:
    """Exact mirror of the v4.4 rule-based _decide_action heuristic for apples-to-apples benchmarking."""
    mask = legal_action_mask(u, sec_ctx)
    if u["phase"] == "walking":
        return ACTION_TO_IDX["advance"]
    at_door = u["phase"] == "at_door" or u["route_idx"] >= len(u["route"]) - 1
    if at_door:
        closed = bool(sec_ctx.get(f"{u['door']}_door_closed", False)) and not bool(sec_ctx.get("power_outage", False))
        if closed:
            total_closed = (
                int(sec_ctx.get("left_door_closed", False))
                + int(sec_ctx.get("right_door_closed", False))
                + int(sec_ctx.get("vent_door_closed", False))
            )
            if not u.get("feint_used", False) and (total_closed >= 2 or sec_ctx.get("power_pct", 100.0) < 75.0):
                return ACTION_TO_IDX["feint"]
            return ACTION_TO_IDX["retreat"]
        return ACTION_TO_IDX["advance"]

    loc = u["route"][u["route_idx"]]
    if unit_id == "UNIT-01" and sec_ctx.get("active_view") == "cctv" and sec_ctx.get("active_cam") == loc:
        if mask[ACTION_TO_IDX["hold"]]:
            return ACTION_TO_IDX["hold"]
    nxt = u["route"][u["route_idx"] + 1] if u["route_idx"] < len(u["route"]) - 1 else None
    if nxt is not None and nxt == sec_ctx.get("vent_snare") and mask[ACTION_TO_IDX["reroute"]]:
        return ACTION_TO_IDX["reroute"]
    if (
        u["route_idx"] == 0
        and len(u["routes"]) > 1
        and (tick + u["route_pick"]) % len(u["routes"]) != u["route_pick"]
        and mask[ACTION_TO_IDX["reroute"]]
    ):
        return ACTION_TO_IDX["reroute"]
    if mask[ACTION_TO_IDX["advance"]]:
        return ACTION_TO_IDX["advance"]
    return int(np.argmax(mask))
