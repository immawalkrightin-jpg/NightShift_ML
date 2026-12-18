"""Train and benchmark CPU PyTorch Dueling Double-DQN policies for Freddy, Lefty, and Mangle."""
from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rl_env import GUARD_ARCHETYPES, UNIT_SPECS, NightShiftRLEnv, heuristic_policy_action  # noqa: E402
from rl_policy import (  # noqa: E402
    ACT_DIM, ACTION_TO_IDX, OBS_DIM, RL_ACTIONS, RL_FEATURES, RL_UNITS, UNIT_SLUGS, AnimatronicQNet,
)

MODEL_DIR = ROOT / "models" / "rl"
FIG_DIR = ROOT / "reports" / "figures"

TRAIN_EPISODES = 1200
VAL_SEEDS = list(range(5000, 5100))
TEST_SEEDS = list(range(9000, 9200))
GAMMA = 0.96
LR = 1.2e-3
BATCH_SIZE = 64
BUFFER_CAP = 25000
HIDDEN = 64


class ReplayBuffer:
    def __init__(self, cap: int = BUFFER_CAP):
        self.cap = cap
        self.ptr = 0
        self.size = 0
        self.s = np.zeros((cap, OBS_DIM), dtype=np.float32)
        self.a = np.zeros(cap, dtype=np.int64)
        self.r = np.zeros(cap, dtype=np.float32)
        self.ns = np.zeros((cap, OBS_DIM), dtype=np.float32)
        self.nm = np.zeros((cap, ACT_DIM), dtype=bool)
        self.d = np.zeros(cap, dtype=np.float32)

    def push(self, s, a, r, ns, nm, d):
        i = self.ptr
        self.s[i] = s
        self.a[i] = a
        self.r[i] = r
        self.ns[i] = ns
        self.nm[i] = nm
        self.d[i] = 1.0 if d else 0.0
        self.ptr = (self.ptr + 1) % self.cap
        self.size = min(self.size + 1, self.cap)

    def sample(self, batch_size: int, rng: np.random.Generator):
        idx = rng.integers(0, self.size, size=batch_size)
        return (
            torch.from_numpy(self.s[idx]),
            torch.from_numpy(self.a[idx]),
            torch.from_numpy(self.r[idx]),
            torch.from_numpy(self.ns[idx]),
            torch.from_numpy(self.nm[idx]),
            torch.from_numpy(self.d[idx]),
        )


def _select_greedy(net: AnimatronicQNet, obs: np.ndarray, mask: np.ndarray) -> int:
    with torch.no_grad():
        q = net(torch.from_numpy(obs).unsqueeze(0))[0].numpy()
    return int(np.argmax(np.where(mask, q, -1e9)))


def _bootstrap_ci(vals: list[float], n_boot: int = 1000, seed: int = 42) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = rng.choice(arr, size=(n_boot, len(arr)), replace=True).mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return round(float(lo), 4), round(float(hi), 4)


def evaluate_policy(unit_id: str, seeds: list[int], mode: str, net: AnimatronicQNet | None = None) -> dict:
    """Evaluate random, heuristic, or dqn controller on exact paired guard seeds."""
    env = NightShiftRLEnv(unit_id, seed=0)
    rewards, wins, drains, ticks_list = [], [], [], []
    by_guard = {g: {"rewards": [], "wins": []} for g in GUARD_ARCHETYPES}
    act_rng = np.random.default_rng(12345)

    for idx, seed in enumerate(seeds):
        gtype = GUARD_ARCHETYPES[idx % len(GUARD_ARCHETYPES)]
        obs, mask = env.reset(guard_type=gtype, seed=seed)
        start_pwr = env.power_pct
        ep_r = 0.0
        done = False
        outcome = "survived"
        while not done:
            if mode == "dqn":
                act = _select_greedy(net, obs, mask)
            elif mode == "heuristic":
                act = heuristic_policy_action(unit_id, env.u, env.sec_ctx(), env.tick)
            else:
                legal = np.where(mask)[0]
                act = int(act_rng.choice(legal))
            obs, mask, r, done, info = env.step(act)
            ep_r += r
            outcome = info.get("outcome", outcome)
        won = 1.0 if outcome in ("security_breach", "power_outage") else 0.0
        rewards.append(ep_r)
        wins.append(won)
        drains.append(max(0.0, start_pwr - env.power_pct))
        ticks_list.append(env.tick)
        by_guard[gtype]["rewards"].append(ep_r)
        by_guard[gtype]["wins"].append(won)

    r_ci = _bootstrap_ci(rewards)
    w_ci = _bootstrap_ci(wins)
    return {
        "episodes": len(seeds),
        "mean_reward": round(float(np.mean(rewards)), 3),
        "reward_ci95": list(r_ci),
        "win_rate": round(float(np.mean(wins)), 4),
        "win_rate_ci95": list(w_ci),
        "avg_power_drained_pct": round(float(np.mean(drains)), 2),
        "avg_ticks": round(float(np.mean(ticks_list)), 2),
        "by_guard": {
            g: {
                "mean_reward": round(float(np.mean(d["rewards"])), 3),
                "win_rate": round(float(np.mean(d["wins"])), 4),
            }
            for g, d in by_guard.items()
        },
    }


def train_unit(unit_id: str, seed: int = 42) -> tuple[AnimatronicQNet, dict]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    env = NightShiftRLEnv(unit_id, seed=seed)
    online = AnimatronicQNet(OBS_DIM, ACT_DIM, hidden=HIDDEN)
    target = copy.deepcopy(online)
    target.eval()
    opt = torch.optim.AdamW(online.parameters(), lr=LR, weight_decay=1e-4)
    loss_fn = nn.SmoothL1Loss()
    buf = ReplayBuffer(BUFFER_CAP)

    ep_rewards, ep_wins = [], []
    best_val_reward = -1e9
    best_state = copy.deepcopy(online.state_dict())
    total_steps = 0

    for ep in range(TRAIN_EPISODES):
        eps = max(0.05, 1.0 - (ep / (TRAIN_EPISODES * 0.72)) * 0.95)
        gtype = GUARD_ARCHETYPES[ep % len(GUARD_ARCHETYPES)]
        obs, mask = env.reset(guard_type=gtype, seed=1000 + ep)
        ep_r = 0.0
        done = False
        outcome = "survived"

        while not done:
            legal = np.where(mask)[0]
            if len(legal) == 1:
                act = int(legal[0])
            elif rng.random() < eps:
                act = int(rng.choice(legal))
            else:
                act = _select_greedy(online, obs, mask)

            nobs, nmask, r, done, info = env.step(act)
            buf.push(obs, act, r, nobs, nmask, done)
            obs, mask = nobs, nmask
            ep_r += r
            outcome = info.get("outcome", outcome)
            total_steps += 1

            if buf.size >= 256 and total_steps % 2 == 0:
                bs, ba, br, bns, bnm, bd = buf.sample(BATCH_SIZE, rng)
                q_pred = online(bs).gather(1, ba.unsqueeze(1)).squeeze(1)
                with torch.no_grad():
                    next_q_online = online(bns).masked_fill(~bnm, -1e9)
                    next_act = next_q_online.argmax(dim=1, keepdim=True)
                    next_q_target = target(bns).gather(1, next_act).squeeze(1)
                    y = br + GAMMA * (1.0 - bd) * next_q_target
                loss = loss_fn(q_pred, y)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(online.parameters(), 2.0)
                opt.step()
                with torch.no_grad():
                    for p, tp in zip(online.parameters(), target.parameters()):
                        tp.data.mul_(0.985).add_(p.data, alpha=0.015)

        ep_rewards.append(round(float(ep_r), 3))
        ep_wins.append(1 if outcome in ("security_breach", "power_outage") else 0)

        if (ep + 1) % 200 == 0:
            online.eval()
            val = evaluate_policy(unit_id, VAL_SEEDS, "dqn", online)
            online.train()
            if val["mean_reward"] > best_val_reward:
                best_val_reward = val["mean_reward"]
                best_state = copy.deepcopy(online.state_dict())

    online.load_state_dict(best_state)
    online.eval()
    return online, {
        "ep_rewards": ep_rewards,
        "ep_wins": ep_wins,
        "best_val_reward": round(float(best_val_reward), 3),
        "total_env_steps": total_steps,
    }


def benchmark_latency_ms(nets: dict[str, AnimatronicQNet], n_iters: int = 500) -> float:
    sample = torch.zeros((1, OBS_DIM), dtype=torch.float32)
    net = next(iter(nets.values()))
    times = []
    with torch.no_grad():
        for _ in range(n_iters):
            t0 = time.perf_counter()
            _ = net(sample)
            times.append((time.perf_counter() - t0) * 1000.0)
    return round(float(np.percentile(times, 95)), 3)


def make_figures(histories: dict, evals: dict, nets: dict[str, AnimatronicQNet]):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.facecolor": "#0d1117", "axes.facecolor": "#161b22",
                         "axes.edgecolor": "#30363d", "text.color": "#e6edf3",
                         "axes.labelcolor": "#e6edf3", "xtick.color": "#c9d1d9",
                         "ytick.color": "#c9d1d9", "grid.color": "#262c36"})

    # Figure 1: Learning curves (rolling 50-ep reward + win rate)
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 6.8), sharex=True)
    colors = {"UNIT-01": "#f0a500", "UNIT-03": "#9b72ff", "UNIT-04": "#ff5b7f"}
    for col, uid in enumerate(RL_UNITS):
        h = histories[uid]
        w = 50
        r_roll = np.convolve(h["ep_rewards"], np.ones(w) / w, mode="valid")
        win_roll = np.convolve(h["ep_wins"], np.ones(w) / w, mode="valid") * 100.0
        xs = np.arange(w, len(h["ep_rewards"]) + 1)
        ax_r, ax_w = axes[0, col], axes[1, col]
        ax_r.plot(xs, r_roll, color=colors[uid], lw=2.0)
        ax_r.axhline(evals[uid]["heuristic"]["mean_reward"], color="#7ee787", ls="--", lw=1.2, label="Heuristic test")
        ax_r.set_title(f"{UNIT_SPECS[uid]['name']} ({uid})", fontsize=11, fontweight="bold")
        ax_r.set_ylabel("Rolling Reward (50 ep)" if col == 0 else "")
        ax_r.grid(True, alpha=0.35)
        ax_r.legend(loc="lower right", fontsize=8, framealpha=0.5)

        ax_w.plot(xs, win_roll, color=colors[uid], lw=2.0)
        ax_w.axhline(evals[uid]["heuristic"]["win_rate"] * 100.0, color="#7ee787", ls="--", lw=1.2, label="Heuristic test")
        ax_w.set_ylabel("Breach / Blackout %" if col == 0 else "")
        ax_w.set_xlabel("Training Episode")
        ax_w.set_ylim(0, 105)
        ax_w.grid(True, alpha=0.35)
    fig.suptitle("NightShift ML v4.5: Dueling Double-DQN Learning Curves (CPU PyTorch)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "rl_learning_curves.png", dpi=150)
    plt.close(fig)

    # Figure 2: Held-out 200-episode policy comparison with 95% CIs
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))
    x = np.arange(len(RL_UNITS))
    width = 0.25
    labels = [UNIT_SPECS[u]["name"] for u in RL_UNITS]
    for k, (mode, name, col) in enumerate([("random", "Random Legal", "#6e7681"),
                                           ("heuristic", "v4.4 Heuristic", "#58a6ff"),
                                           ("dqn", "v4.5 Double-DQN", "#3fb950")]):
        wins = [evals[u][mode]["win_rate"] * 100.0 for u in RL_UNITS]
        w_err = [
            [(evals[u][mode]["win_rate"] - evals[u][mode]["win_rate_ci95"][0]) * 100.0 for u in RL_UNITS],
            [(evals[u][mode]["win_rate_ci95"][1] - evals[u][mode]["win_rate"]) * 100.0 for u in RL_UNITS],
        ]
        rews = [evals[u][mode]["mean_reward"] for u in RL_UNITS]
        r_err = [
            [evals[u][mode]["mean_reward"] - evals[u][mode]["reward_ci95"][0] for u in RL_UNITS],
            [evals[u][mode]["reward_ci95"][1] - evals[u][mode]["mean_reward"] for u in RL_UNITS],
        ]
        off = (k - 1) * width
        b1 = ax1.bar(x + off, wins, width, yerr=w_err, capsize=3, color=col, label=name)
        ax2.bar(x + off, rews, width, yerr=r_err, capsize=3, color=col, label=name)
        for rect, v, eh in zip(b1, wins, w_err[1]):
            ax1.text(rect.get_x() + rect.get_width() / 2, v + eh + 1.8, f"{v:.0f}%", ha="center", va="bottom", fontsize=8)
    ax1.set_xticks(x, labels)
    ax1.set_ylabel("Breach or Blackout Rate (%)")
    ax1.set_ylim(0, 112)
    ax1.set_title("Held-Out Win Rate (200 Paired Seeds, 95% CI)")
    ax1.grid(axis="y", alpha=0.35)
    ax1.legend(fontsize=8.5, framealpha=0.6)

    ax2.set_xticks(x, labels)
    ax2.set_ylabel("Mean Episode Reward")
    ax2.set_title("Held-Out Mean Reward (200 Paired Seeds, 95% CI)")
    ax2.grid(axis="y", alpha=0.35)
    fig.suptitle("Held-Out Policy Benchmark Across 4 Guard Archetypes", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "rl_policy_comparison.png", dpi=150)
    plt.close(fig)

    # Figure 3: Q-value strategy maps explaining each animatronic's learned behavior
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.3))
    pwrs = np.linspace(0.10, 0.95, 10)

    # Panel A: Freddy Feint vs Retreat Q-advantage at closed Right Door
    grid_f = np.zeros((3, len(pwrs)))
    for r_i, other_c in enumerate([0.0, 0.5, 1.0]):
        for c_i, p in enumerate(pwrs):
            obs = np.array([p, 0.5, 1.0, 1.0, 1.0, other_c, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2, 0.5], dtype=np.float32)
            with torch.no_grad():
                q = nets["UNIT-01"](torch.from_numpy(obs).unsqueeze(0))[0].numpy()
            grid_f[r_i, c_i] = q[ACTION_TO_IDX["feint"]] - q[ACTION_TO_IDX["retreat"]]
    im0 = axes[0].imshow(grid_f, aspect="auto", cmap="coolwarm", origin="lower", vmin=-2.0, vmax=2.0)
    axes[0].set_yticks([0, 1, 2], ["0 other", "1 other", "2 other"])
    axes[0].set_xticks([0, 4, 9], ["10%", "50%", "95%"])
    axes[0].set_xlabel("Guard Battery (%)")
    axes[0].set_ylabel("Other Doors Closed")
    axes[0].set_title("Freddy: Q(feint) - Q(retreat)\n(+Red = Drain Feint, -Blue = Retreat)")
    fig.colorbar(im0, ax=axes[0], shrink=0.82)

    # Panel B: Lefty Reroute (Floor->Vent) Q-advantage at CAM_07
    grid_l = np.zeros((4, len(pwrs)))
    l_states = [
        ("R-Door Open\nVent Clear", 0.0, 0.0),
        ("R-Door Closed\nVent Clear", 1.0, 0.0),
        ("R-Door Open\nVent Snared", 0.0, 1.0),
        ("R-Door Closed\nVent Snared", 1.0, 1.0),
    ]
    for r_i, (_, r_closed, alt_snare) in enumerate(l_states):
        for c_i, p in enumerate(pwrs):
            obs = np.array([p, 0.35, 0.0, 0.0, r_closed, 0.0, 0.0, 0.0, 0.0, alt_snare, 0.0, 0.0, 0.2, 0.45], dtype=np.float32)
            with torch.no_grad():
                q = nets["UNIT-03"](torch.from_numpy(obs).unsqueeze(0))[0].numpy()
            grid_l[r_i, c_i] = q[ACTION_TO_IDX["reroute"]] - q[ACTION_TO_IDX["advance"]]
    im1 = axes[1].imshow(grid_l, aspect="auto", cmap="coolwarm", origin="lower", vmin=-2.5, vmax=2.5)
    axes[1].set_yticks(range(4), [s[0] for s in l_states], fontsize=8)
    axes[1].set_xticks([0, 4, 9], ["10%", "50%", "95%"])
    axes[1].set_xlabel("Guard Battery (%)")
    axes[1].set_title("Lefty: Q(vent) - Q(floor) at CAM 07\n(+Red = Switch to Vents, -Blue = Floor)")
    fig.colorbar(im1, ax=axes[1], shrink=0.82)

    # Panel C: Mangle Reroute (Overhead->Side Duct) Q-advantage at CAM_06
    ticks_grid = np.linspace(0.05, 0.90, 10)
    grid_m = np.zeros((3, len(ticks_grid)))
    m_states = [
        ("Overhead Clear\nVent Open", 0.0, 0.0),
        ("Overhead Snared\nVent Open", 1.0, 0.0),
        ("Overhead Snared\nVent Closed", 1.0, 1.0),
    ]
    for r_i, (_, snare_ov, v_closed) in enumerate(m_states):
        for c_i, tp in enumerate(ticks_grid):
            obs = np.array([0.65, tp, 0.0, 0.0, v_closed, 0.0, 0.0, 0.0, snare_ov, 0.0, 0.0, 0.0, 0.2, 0.45], dtype=np.float32)
            with torch.no_grad():
                q = nets["UNIT-04"](torch.from_numpy(obs).unsqueeze(0))[0].numpy()
            grid_m[r_i, c_i] = q[ACTION_TO_IDX["reroute"]] - q[ACTION_TO_IDX["advance"]]
    im2 = axes[2].imshow(grid_m, aspect="auto", cmap="coolwarm", origin="lower", vmin=-2.5, vmax=2.5)
    axes[2].set_yticks(range(3), [s[0] for s in m_states], fontsize=8)
    axes[2].set_xticks([0, 4, 9], ["12 AM", "3 AM", "5:30 AM"])
    axes[2].set_xlabel("Shift Clock Progress")
    axes[2].set_title("Mangle: Q(side duct) - Q(overhead)\n(+Red = Side Duct, -Blue = Overhead)")
    fig.colorbar(im2, ax=axes[2], shrink=0.82)

    fig.suptitle("Learned Strategic Q-Value Decision Maps (Dueling Double-DQN)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "rl_qvalue_strategy_map.png", dpi=150)
    plt.close(fig)


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    nets: dict[str, AnimatronicQNet] = {}
    histories: dict[str, dict] = {}
    evals: dict[str, dict] = {}

    for i, uid in enumerate(RL_UNITS):
        t0 = time.perf_counter()
        net, hist = train_unit(uid, seed=101 + i * 37)
        elapsed = time.perf_counter() - t0
        nets[uid] = net
        histories[uid] = hist

        res_rand = evaluate_policy(uid, TEST_SEEDS, "random")
        res_heur = evaluate_policy(uid, TEST_SEEDS, "heuristic")
        res_dqn = evaluate_policy(uid, TEST_SEEDS, "dqn", net)
        evals[uid] = {"random": res_rand, "heuristic": res_heur, "dqn": res_dqn,
                      "train_seconds": round(elapsed, 2), "best_val_reward": hist["best_val_reward"],
                      "total_env_steps": hist["total_env_steps"]}

        slug = UNIT_SLUGS[uid]
        ckpt_path = MODEL_DIR / f"{slug}_dqn.pt"
        torch.save({
            "unit_id": uid,
            "unit_name": UNIT_SPECS[uid]["name"],
            "obs_dim": OBS_DIM,
            "act_dim": ACT_DIM,
            "hidden": HIDDEN,
            "state_dict": net.state_dict(),
        }, ckpt_path)
        print(
            f"{uid} ({UNIT_SPECS[uid]['name']:14s}) | "
            f"Rand: win={res_rand['win_rate']*100:4.1f}% r={res_rand['mean_reward']:5.2f} | "
            f"Heur: win={res_heur['win_rate']*100:4.1f}% r={res_heur['mean_reward']:5.2f} | "
            f"DQN: win={res_dqn['win_rate']*100:4.1f}% r={res_dqn['mean_reward']:5.2f} | "
            f"{elapsed:.1f}s ({ckpt_path.stat().st_size/1024:.1f} KB)",
            flush=True,
        )

    p95_ms = benchmark_latency_ms(nets)
    make_figures(histories, evals, nets)

    schema = {
        "features": list(RL_FEATURES),
        "actions": list(RL_ACTIONS),
        "units": {uid: {"name": UNIT_SPECS[uid]["name"], "slug": UNIT_SLUGS[uid], "checkpoint": f"{UNIT_SLUGS[uid]}_dqn.pt"}
                  for uid in RL_UNITS},
        "guard_archetypes": list(GUARD_ARCHETYPES),
        "obs_dim": OBS_DIM,
        "act_dim": ACT_DIM,
        "hidden_dim": HIDDEN,
    }
    (MODEL_DIR / "schema.json").write_text(json.dumps(schema, indent=2), encoding="utf-8")

    metadata = {
        "algorithm": "Dueling Double-DQN with Legal Action Masking",
        "device": "cpu",
        "vram_mb": 0,
        "p95_inference_ms": p95_ms,
        "train_episodes_per_unit": TRAIN_EPISODES,
        "val_episodes": len(VAL_SEEDS),
        "test_episodes": len(TEST_SEEDS),
        "hyperparameters": {"gamma": GAMMA, "lr": LR, "batch_size": BATCH_SIZE, "hidden": HIDDEN},
        "total_train_seconds": round(time.perf_counter() - t_start, 2),
        "units": evals,
    }
    (MODEL_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved models/rl artifacts + 3 figures. CPU p95 inference: {p95_ms:.3f} ms, VRAM: 0 MB")


if __name__ == "__main__":
    main()
