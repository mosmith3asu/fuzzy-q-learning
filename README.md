# Fuzzy Q-Learning for Variable-Admittance Human–Robot Co-Manipulation

![Python](https://img.shields.io/badge/python-3.7%2B-blue)
![NumPy](https://img.shields.io/badge/numpy-✓-013243)
![SciPy](https://img.shields.io/badge/scipy-✓-8CAAE6)
![License](https://img.shields.io/badge/license-MIT-green)

A reinforcement-learning controller that **tunes a robot's damping online** while a person physically guides it toward a goal. A **Fuzzy Q-Learning (FQL)** agent watches the continuous interaction state (velocity, acceleration, the human's force and its rate of change). It picks the damping that keeps the shared motion smooth, with the least jerk, so the movement feels like a natural human reach.

The repository has:

- a **from-scratch FQL implementation** (fuzzy inference system, per-rule Q-tables, eligibility traces, directed and undirected exploration),
- a **simulated 1-DoF admittance environment** with a spring–damper human model for offline training,
- a **minimum-jerk trajectory optimiser and human impedance model** used as the reference for natural motion,
- **recorded data from 4 human participants** who trained the agent online, plus scripts to plot it.

<p align="center">
  <img src="docs/figures/subjects_learning.png" width="100%" alt="Episode reward and length per subject"><br>
  <em>Online learning with four participants. Episode reward (negative peak jerk) trends upward for every subject.</em>
</p>

---

## Table of contents

- [Motivation](#motivation)
- [System architecture](#system-architecture)
- [Method](#method)
  - [Admittance environment](#1-admittance-environment)
  - [Fuzzy inference system](#2-fuzzy-inference-system-fis)
  - [Fuzzy Q-Learning](#3-fuzzy-q-learning-fql)
  - [Reward: minimising jerk](#4-reward-minimising-jerk)
  - [Minimum-jerk reference and human model](#5-minimum-jerk-reference-and-human-model)
- [Tools and libraries](#tools-and-libraries)
- [Repository structure](#repository-structure)
- [Getting started](#getting-started)
- [Configuration](#configuration)
- [Results](#results)
- [Known issues](#known-issues)
- [References](#references)
- [License](#license)

---

## Motivation

In **physical human–robot interaction (pHRI)** the robot is often run under *admittance control*: it measures the force a person applies and moves as if it were a virtual mass–damper. The damping coefficient sets the trade-off:

| Damping $C_d$ | Feel for the human | Downside |
|---|---|---|
| Low | Light and responsive | Overshoot, oscillation, jerky motion |
| High | Stable and precise | Sluggish; the human must push harder |

No single fixed value suits every phase of a reach, or every person. Here the damping is the **action of an RL agent**, and the agent learns *when* to stiffen and *when* to relax. Because the state is continuous and noisy, the agent uses a **fuzzy** state representation rather than a discretised grid. Each fuzzy rule learns its own Q-values, and the rules' outputs blend into a smooth, continuous damping command.

---

## System architecture

The controller runs **two nested loops at different rates**. The admittance loop integrates the dynamics at 100 Hz. The learning loop updates the fuzzy Q-function and picks a new damping every 10 admittance steps (10 Hz).

```mermaid
flowchart TB
    HUMAN(["Human operator<br/>applies force F_H to the end-effector<br/>(simulated: spring-damper pulling to the goal)"])

    subgraph ADM["Admittance loop · 100 Hz · Environment.py"]
        direction LR
        DYN["Virtual dynamics<br/>m·a = F_H − C_d·v"]
        INT["Integrate a → v → x<br/>differentiate → jerk, dF_H/dt"]
        MEM["Buffer jerk samples<br/>for 10 steps"]
        DYN --> INT --> MEM
    end

    subgraph FQL["Learning loop · 10 Hz · run_FQL.py + FIS.py"]
        direction LR
        X["State X_t<br/>[v, a, F_H, dF_H/dt]"]
        FIS["Fuzzify<br/>3 triangular sets × 4 inputs<br/>→ 81 rules, strengths φ_i"]
        SEL["Choose action per rule<br/>argmax_j q[i,j] + η + ρ"]
        U["Blend into one action<br/>C_d = Σ φ_i · A[a_i]"]
        R["Reward<br/>r = −(max |jerk|)²"]
        UPD["TD error + eligibility trace<br/>q ← q + α·δ·e"]
        X --> FIS --> SEL --> U
        R --> UPD
        UPD -. "updated Q-table" .-> SEL
    end

    HUMAN -- "force F_H" --> ADM
    ADM -- "robot motion x, v" --> HUMAN
    ADM == "every 10 steps: state X_t + jerk buffer" ==> FQL
    FQL == "damping C_d, held for 10 steps" ==> ADM
```

**Per learning step**, the agent:

1. reads the continuous state $X_t$ and fuzzifies it into normalised rule strengths $\phi_i(X_t)$;
2. picks one crisp action $a_i$ for each rule from the set $A = \lbrace 10,\ 22.5,\ 50 \rbrace$;
3. blends the rule actions into one damping command $C_d = \sum_i \phi_i A[a_i]$;
4. holds $C_d$ for 10 admittance steps while the jerk samples are buffered;
5. turns that buffer into a reward, then updates the eligibility trace and the Q-table.

---

## Method

### 1. Admittance environment

`Environment.py` models a 1-DoF end-effector of mass $m = 1.3$ moving from $x_0 = 0$ to the goal $x_g = 5$. The action is the robot's damping $C_d$:

$$
F_H = K_H\,(x_g - x) - D_H\,\dot x \qquad
F_R = -C_d\,\dot x \qquad
m\,\ddot x = F_H + F_R
$$

The simulated human is a spring–damper pulling toward the goal ($K_H = 10$, $D_H = 1$). The states are integrated with forward Euler at $\Delta t = 0.01$ s. Jerk and $\dot F_H$ come from finite differences. An episode ends when every state is within 0.01 of the goal, or after 30 s. The interface follows the familiar Gym pattern: `reset()`, `step(action) → (obs, reward, done, info)` and `render()`.

<p align="center">
  <img src="docs/figures/sim_episode.png" width="90%" alt="Simulated episode"><br>
  <em>One simulated episode: the agent's damping (bottom right) moves between the crisp actions as the reach progresses.</em>
</p>

### 2. Fuzzy inference system (FIS)

`FIS.py` splits each input evenly into $k$ **triangular membership functions**. The two outer sets are open-shouldered, so their membership stays at 1 beyond their centres. The rule base is the Cartesian product of the input sets ($3^4 = 81$ rules). Each rule's firing strength is the **product t-norm** of its memberships, normalised over all rules:

$$
\phi_i(X) = \frac{\prod_{n} \mu_{i,n}(x_n)}{\sum_{r}\prod_{n} \mu_{r,n}(x_n)}, \qquad \sum_i \phi_i = 1 .
$$

<p align="center">
  <img src="docs/figures/fis_membership.png" width="100%" alt="FIS membership functions"><br>
  <em>Membership functions used by <code>run_FQL.py</code>: negative (N), zero (Z) and positive (P) sets for each state variable.</em>
</p>

### 3. Fuzzy Q-Learning (FQL)

The learner follows Jouffe's FQL (1998). Every rule $i$ keeps a row of q-values $q[i, j]$, one for each crisp action $j$, so the table is 81 × 3.

| Quantity | Expression |
|---|---|
| Rule action (exploration) | $a_i = \arg\max_j \big(q[i,j] + \eta_{ij} + \rho_{ij}\big)$ |
| Undirected noise | $\eta_{ij} \sim \text{Exp}(1)$, scaled by $s_p \cdot \text{range}(q[i,:])$ |
| Directed bonus | $\rho_{ij} = \theta / e^{\,n_{ij}}$, where $n_{ij}$ counts how often the action was chosen |
| Global action | $U_t = \sum_i \phi_i(X_t)\, A[a_i]$ |
| Global Q | $Q(X_t, U_t) = \sum_i \phi_i(X_t)\, q[i, a_i]$ |
| Greedy value | $V^{\star}(X_{t+1}) = \sum_i \phi_i(X_{t+1}) \max_j q[i,j]$ |
| TD error | $\delta = r_{t+1} + \gamma V^{\star}(X_{t+1}) - Q(X_t, U_t)$ |
| Eligibility trace | $e \leftarrow \gamma\lambda e,\quad e[i, a_i] \mathrel{+}= \phi_i(X_t)$ |
| Update | $q \leftarrow q + \alpha\, \delta\, e$ |

**Exploration schedule.** Training runs for 50 episodes. The first 5 are warm-up with maximum exploration ($s_p = 5$). Over the middle 40, $s_p$ decays linearly to 0.1, and the last 5 run nearly greedily. An ε-greedy selector (`get_Ut_Xt_EPSILON_GREEDY`) is also provided as an alternative.

### 4. Reward: minimising jerk

Smooth human reaching follows a minimum-jerk profile (Flash & Hogan, 1985). The reward for each 10-step learning interval is therefore the negative squared peak jerk:

$$
r_{t+1} = -\Big(\max_{\tau \in (t,\,t+1]} |\dddot x_\tau|\Big)^2 .
$$

High damping during fast motion, or sudden drops in damping, produce jerk spikes, and the reward penalises them heavily.

### 5. Minimum-jerk reference and human model

`HC.py` provides two pieces:

- **`MinJerkOptimization`** solves for the jerk input $u(t)$ of a triple integrator ($\dddot x = u$) that minimises $\lVert u \rVert_2$ and still reaches the target state, using `scipy.optimize.minimize`. Two *bias* terms model imperfect human planning:
  - `myopia` discounts future jerk;
  - `rushed` penalises time spent far from the goal.
- **`ImpedanceController`** models a human tracking that planned trajectory with stiffness, damping and a look-ahead horizon `tauf`.

`Environment.render()` overlays the minimum-jerk reference on every simulated episode. The earlier environment in `BU1/` used these two classes as the human model.

---

## Tools and libraries

| Tool | Used for |
|---|---|
| **Python 3.7+** | Implementation language |
| **NumPy** | Rule base, Q-tables, eligibility traces, dynamics integration |
| **SciPy** (`optimize.minimize`) | Minimum-jerk trajectory optimisation in `HC.py` |
| **Matplotlib** | Live training plots, episode rendering, figures |
| `itertools.product` | Building the fuzzy rule base |
| `dataclasses` | Grouping experiment configuration (`FQL_Config`) |
| ROS-based physical test bench | Collecting the human-subject sessions in `Data/` (the hardware interface code is not included in this repository) |

---

## Repository structure

```
fuzzy-q-learning/
├── run_FQL.py               # Entry point: FQL agent (FQLhandler), config, training loop
├── FIS.py                   # Triangular fuzzy sets and the fuzzy inference system
├── Environment.py           # 1-DoF admittance environment with simulated human
├── HC.py                    # Minimum-jerk optimiser + human impedance controller
├── Fig_FIS_Demo.png         # Membership-function demo produced by `python FIS.py`
├── Data/
│   ├── *.npz                # Recorded human-subject training sessions (4 subjects)
│   ├── view_data.py         # Loads sessions and plots learning / trajectory results
│   └── plts/                # Per-subject figures produced by view_data.py
├── docs/
│   ├── make_figures.py      # Regenerates every figure in this README
│   └── figures/             # README figures
├── BU1/                     # Earlier object-oriented FQL version (FuzzySet, StateVariable, FQL, FIS)
├── run_FQL_BU*.py           # Snapshots of earlier training scripts
├── Environment_BU11_29.py   # Snapshot of an earlier environment
└── testing.py               # Scratch test of the dataclass config
```

---

## Getting started

### Install

```bash
git clone https://github.com/mosmith3asu/fuzzy-q-learning.git
cd fuzzy-q-learning
pip install numpy scipy matplotlib
```

### Train the agent in simulation

```bash
python run_FQL.py
```

The script first renders a baseline episode with zero robot damping. It then trains for `FQL_Config.num_episodes`, printing the reward, damping and Q-range at every learning step. After each episode it opens a window with the states, the damping profile and the minimum-jerk reference; close the window to continue.

### Inspect the fuzzy partition

```bash
python FIS.py          # prints rule count / firing strengths and saves Fig_FIS_Demo.png
```

### Plot the human-subject data

```bash
cd Data
python view_data.py    # writes plts/Fig_Subject{1..4}_{LearnResults,TrajResults}.png
```

### Regenerate the README figures

```bash
python docs/make_figures.py
```

### Adapt to a new task

The FQL agent only needs an environment that exposes `reset()` and `step(action)` and returns a continuous state vector. To use it elsewhere:

1. define the fuzzy partition with `FIS.add_fuzzy_set(name, [lo, hi], k)` for each state variable, then call `FIS.generate_rules()`;
2. set the crisp action set `self.A` in `FQLhandler`;
3. replace `memory2reward()` with your own reward over the buffered step samples.

---

## Configuration

The main settings are in `FQL_Config` and `FQLhandler` in `run_FQL.py`:

| Parameter | Value | Meaning |
|---|---|---|
| `num_episodes` | 50 | Training episodes |
| `max_epi_duration` | 30 s | Episode time limit |
| `fs_admittance` / `fs_learning` | 100 Hz / 10 Hz | Admittance and learning rates |
| `alpha` | 0.05 | Learning rate α |
| `gamma` | 0.8 | Discount factor γ |
| `lam` | 0.5 | Eligibility-trace decay λ |
| `w_undir_explore` ($s_p$) | 5 → 0.1 | Undirected exploration scale (scheduled) |
| `w_dir_explore` (θ) | 10 | Directed exploration bonus |
| `A` | {10, 22.5, 50} | Crisp damping actions |
| FIS inputs | v ∈ [−10, 10], a ∈ [−5, 5], F ∈ [−5, 5], dF/dt ∈ [−5, 5]; 3 sets each | Fuzzy partition (81 rules) |
| `mass`, `K_human`, `D_human` | 1.3, 10, 1 | Simulated plant and human |

---

## Results

### Human-subject sessions

Four participants each trained an agent online on the physical setup: 48 episodes for Subjects 1–3 and 20 for Subject 4. The episode reward (negative peak jerk) has a positive linear trend for all four subjects. Averaged over the first five and last five episodes:

| Subject | Episodes | Mean reward, first 5 | Mean reward, last 5 | Mean length, first 5 → last 5 |
|---|---|---|---|---|
| 1 | 48 | −946 | −693 | 10.6 s → 8.6 s |
| 2 | 48 | −1063 | −583 | 11.5 s → 9.0 s |
| 3 | 48 | −1184 | −439 | 13.2 s → 13.2 s |
| 4 | 20 | −1375 | −780 | 11.5 s → 8.6 s |

The rewards are noisy from one episode to the next, as expected with a human in the loop and a single session per subject. More participants and repeated sessions would be needed to make a statistical claim.

<p align="center">
  <img src="docs/figures/subjects_trajectory.png" width="100%" alt="Final-episode trajectories"><br>
  <em>Last recorded episode for each subject. Top: hand velocity compared with a minimum-jerk profile covering the same distance. Bottom: the damping the agent chose (10-sample moving average).</em>
</p>

The agent learned a different damping schedule for each participant. Subjects 1 and 4 got low damping mid-reach and high damping near the goal, which helps them stop. Subject 3 got high damping at the start and a lower, steady value afterwards.

---

## Known issues

- In `FQLhandler.get_Qt_XtUt(..., Ut='optimal')` the greedy value is computed with `np.argmax` (action **indices**) rather than `np.max` (q-**values**). The [FQL table](#3-fuzzy-q-learning-fql) shows the intended $V^{\star}$.
- `get_Ut_Xt` sets `action_frequency[:, ai] = phi_i` rather than incrementing a count for each rule, so the directed-exploration bonus does not track the cumulative counts $n_{ij}$ exactly.
- Training scripts open interactive Matplotlib windows and block until they are closed.

---

## References

1. L. Jouffe, "Fuzzy inference system learning by reinforcement methods," *IEEE Trans. Systems, Man, and Cybernetics, Part C*, 28(3):338–355, 1998.
2. S. S. Masoumzadeh, H. Hlavacs, L. Tomás, "A Self-Adaptive Performance-Aware Capacity Controller in Overbooked Datacenters," *ICCAC*, pp. 12–23, IEEE, 2016. The early code in `BU1/` started from the authors' [Fuzzy-Q-Learning](https://github.com/seyedsaeidmasoumzadeh/Fuzzy-Q-Learning) implementation.
3. T. Flash, N. Hogan, "The coordination of arm movements: an experimentally confirmed mathematical model," *Journal of Neuroscience*, 5(7):1688–1703, 1985.

---

## License

Released under the MIT License.
