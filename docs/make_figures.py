"""
Regenerate the figures used in the README.

    python docs/make_figures.py

Writes PNGs to docs/figures/. Uses only the code and recorded data already in
this repository (FIS.py, Environment.py, run_FQL.py and Data/*.npz).
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "docs", "figures")
sys.path.insert(0, ROOT)
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
})
C_OBS, C_REF, C_ACT = "#1f6feb", "#d9822b", "#2da44e"

# Recorded sessions (same files and end-trims as Data/view_data.py)
SESSIONS = [
    ("YOUSEF_Data_-Date_11_17_2022-Time_18_55_40.npz", -20),
    ("NEERAJ_Data_-Date_11_17_2022-Time_19_40_51.npz", -45),
    ("Data_-Date_11_18_2022-Time_15_41_44.npz", -10),
    ("Data_-Date_11_18_2022-Time_17_07_38.npz", -1),
]


def mjt_velocity_profile(tau):
    """Normalised minimum-jerk velocity profile (integrates to 1 over tau in [0, 1])."""
    return 30 * tau**2 - 60 * tau**3 + 30 * tau**4


# ---------------------------------------------------------------------------
# 1. Fuzzy membership functions of the FIS used by run_FQL.py
# ---------------------------------------------------------------------------
def fig_fis():
    from run_FQL import FIS

    labels = {
        "v": r"velocity $v$",
        "a": r"acceleration $\dot v$",
        "F": r"human force $F_H$",
        "dFdt": r"force rate $\dot F_H$",
    }
    names = ["N", "Z", "P"]
    fig, axs = plt.subplots(1, 4, figsize=(13, 2.6), sharey=True)
    for ax, key in zip(axs, FIS.state_vars):
        fsets = FIS.state_vars[key].fuzzy_sets
        lo = fsets[0].loc - fsets[0].width
        hi = fsets[-1].loc + fsets[-1].width
        x = np.linspace(lo, hi, 600)
        for name, s in zip(names, fsets):
            ax.plot(x, [s.membership(v) for v in x], lw=2, label=name)
        ax.set_xlabel(labels[key])
        ax.set_ylim(-0.05, 1.1)
    axs[0].set_ylabel(r"membership $\mu$")
    axs[-1].legend(title="set", loc="center right", frameon=False)
    fig.suptitle(
        f"Fuzzy partition of the 4-D state: 3 triangular sets per input -> {FIS.nRules} rules",
        y=1.04,
    )
    fig.savefig(os.path.join(OUT, "fis_membership.png"))
    plt.close(fig)


# ---------------------------------------------------------------------------
# 2. One simulated episode (Environment.py + FQLhandler from run_FQL.py)
# ---------------------------------------------------------------------------
def fig_simulation(n_train=20, seed=0):
    import run_FQL as R
    from Environment import Environment

    np.random.seed(seed)
    cfg = R.FQL_Config
    model = R.FQLhandler()
    env = Environment(**R.obj2dict(cfg.ENV))

    def run_episode():
        x0 = env.reset()
        u0 = model.get_action(x0)
        buf = []
        for itau, _ in enumerate(cfg.ENV.timeseries):
            cd = model.eval_Ut(u0)
            x1, r, done, _ = env.step(cd)
            buf.append(r)
            if itau % cfg.fs_k == 0:
                rt1 = model.memory2reward(buf)
                et0 = model.update_EligibiltyTrace(u0)
                model.update_Q(et0, x0, u0, x1, rt1)
                buf, x0 = [], x1
                u0 = model.get_action(x0)
            env.memory_update()
            if done:
                break

    for _ in range(n_train):
        run_episode()
    run_episode()
    m = {k: np.asarray(v) for k, v in env.memory.items()}
    t = m["time_stamp"]
    T = t[-1]
    tau = np.clip(t / T, 0, 1)
    D = cfg.ENV.desired_pos - cfg.ENV.start_pos

    fig, axs = plt.subplots(2, 2, figsize=(11, 5), sharex=True)
    ax = axs[0, 0]
    ax.plot(t, m["pos"], c=C_OBS, lw=2, label="simulated")
    ax.axhline(cfg.ENV.desired_pos, c="k", ls=":", label="goal")
    ax.set_ylabel("position")
    ax.legend(frameon=False)
    ax = axs[0, 1]
    ax.plot(t, m["vel"], c=C_OBS, lw=2, label="simulated")
    ax.plot(t, D / T * mjt_velocity_profile(tau), c=C_REF, ls="--", lw=2,
            label="min-jerk reference")
    ax.set_ylabel("velocity")
    ax.legend(frameon=False)
    ax = axs[1, 0]
    ax.plot(t, m["Fext"], c=C_OBS, lw=2)
    ax.set_ylabel(r"human force $F_H$")
    ax.set_xlabel("time [s]")
    ax = axs[1, 1]
    ax.plot(t, m["action"], c=C_ACT, lw=2)
    for a in cfg.FQL.crisp_actions:
        ax.axhline(a, c="0.6", ls=":", lw=1)
    ax.set_ylabel(r"robot damping $C_d$")
    ax.set_xlabel("time [s]")
    fig.suptitle(f"Simulated co-manipulation episode after {n_train} training episodes "
                 "(dotted lines: crisp actions)", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "sim_episode.png"))
    plt.close(fig)


# ---------------------------------------------------------------------------
# 3 & 4. Human-subject sessions recorded in Data/
# ---------------------------------------------------------------------------
def load_session(fname, trim):
    data = np.load(os.path.join(ROOT, "Data", fname), allow_pickle=True)["a"]
    last = data[-2]
    reward = np.asarray(last["Episode Reward"], float)[:-1]  # final entry is an empty placeholder
    length = np.asarray(last["Episode Length"], float)[:-1]
    vel = np.asarray(last["Velocity"], float)
    damp = np.asarray(last["Damping"], float)
    start = int(np.flatnonzero(np.abs(vel) > 0.05)[0])
    return reward, length, vel[start:trim], damp[start:trim]


def smooth(y, w=10):
    k = np.ones(w) / w
    return np.convolve(np.pad(y, (w // 2, w - w // 2 - 1), mode="edge"), k, mode="valid")


def fig_subjects():
    sessions = [load_session(f, t) for f, t in SESSIONS]
    n = len(sessions)

    # Learning curves
    fig, axs = plt.subplots(2, n, figsize=(13, 4.6), sharey="row")
    for i, (reward, length, _, _) in enumerate(sessions):
        ep = np.arange(1, len(reward) + 1)
        for ax, y, lab in ((axs[0, i], reward, "episode reward"),
                           (axs[1, i], length, "episode length [s]")):
            ax.plot(ep, y, c=C_OBS, lw=1.5, marker="o", ms=2.5)
            a, b = np.polyfit(ep, y, 1)
            ax.plot(ep, a * ep + b, c=C_REF, lw=2, ls="--", label="linear trend")
            if i == 0:
                ax.set_ylabel(lab)
        axs[0, i].set_title(f"Subject {i + 1}  ({len(reward)} episodes)")
        axs[1, i].set_xlabel("episode")
    axs[0, 0].legend(frameon=False, loc="lower right")
    fig.suptitle("Online learning with human participants: episode reward and task time "
                 "per episode (dashed: linear trend)", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "subjects_learning.png"))
    plt.close(fig)

    # Final-episode trajectories
    fig, axs = plt.subplots(2, n, figsize=(13, 4.6), sharex=True)
    for i, (_, _, vel, damp) in enumerate(sessions):
        tau = np.linspace(0, 1, len(vel))
        axs[0, i].plot(tau, vel, c=C_OBS, lw=2, label="observed")
        axs[0, i].plot(tau, vel.mean() * mjt_velocity_profile(tau), c=C_REF, ls="--",
                       lw=2, label="min-jerk (same distance)")
        axs[1, i].plot(tau, smooth(damp), c=C_ACT, lw=2)
        axs[0, i].set_title(f"Subject {i + 1}")
        axs[1, i].set_xlabel("normalised time")
    axs[0, 0].set_ylabel("velocity")
    axs[1, 0].set_ylabel(r"robot damping $C_d$")
    axs[0, 0].legend(frameon=False, fontsize=8, loc="lower center")
    fig.suptitle("Last recorded episode per subject: hand velocity vs. minimum-jerk profile, "
                 "and the damping the agent chose", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "subjects_trajectory.png"))
    plt.close(fig)


if __name__ == "__main__":
    fig_fis()
    fig_simulation()
    fig_subjects()
    print("Figures written to", OUT)
