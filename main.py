# -*- coding: utf-8 -*-
"""
============================================================
  Chennai Arterial Corridor - 3-Junction Traffic Signal
  Simulation  (Python standard libraries only)
============================================================
  Controllers : Fixed-Time Baseline  |  Q-Learning RL
  Traffic Mix : 70% two-wheelers, 30% cars/buses
  Scenarios   : Normal | Peak Hour | Incident
  Episodes    : 200 per scenario per controller
  Metrics     : Avg delay per vehicle (s),
                Avg queue length per cycle (veh)
  Each sim step = 1 complete signal cycle (realistic
  queue-buildup when demand exceeds fixed green capacity)
============================================================
"""

import sys
import random
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")          # save to file; no display required
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ── Force UTF-8 on Windows consoles ──────────────────────────
try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass  # Python < 3.7  (reconfigure added in 3.7)

# ─────────────────────────────────────────────────────────────
#  1.  GLOBAL CONFIGURATION
# ─────────────────────────────────────────────────────────────
random.seed(42)
np.random.seed(42)

NUM_JUNCTIONS  = 3
NUM_EPISODES   = 200
CYCLES_PER_EP  = 60   # signal cycles per episode (~1 hr of real time)

# Traffic mix (Chennai: 70% two-wheelers)
TWO_WHEELER_PCT = 0.70
SAT_FLOW_CAR    = 1.20   # saturation flow -- cars       (veh/s/lane)
SAT_FLOW_2W     = 1.80   # saturation flow -- two-wheelers (veh/s/lane)
BLENDED_SAT     = (TWO_WHEELER_PCT * SAT_FLOW_2W
                   + (1.0 - TWO_WHEELER_PCT) * SAT_FLOW_CAR)
# = 0.70*1.80 + 0.30*1.20 = 1.62 veh/s/lane

AMBER_SEC  = 4   # amber + all-red clearance seconds per cycle
MIN_GREEN  = 10  # minimum green for any phase (seconds)

# Fixed-Time controller (seconds)
FIXED_GREEN_NS = [15, 18, 15]   # NS green per junction
FIXED_CYCLE    = [50, 55, 50]   # total cycle per junction
# Derived EW green: FIXED_CYCLE[j] - FIXED_GREEN_NS[j] - AMBER_SEC
#  Junction 0: 31 s EW  |  Junction 1: 33 s EW  |  Junction 2: 31 s EW

# RL action space: NS green duration options (seconds)
# EW green = cycle_length - NS_green - AMBER_SEC (clamped to >= MIN_GREEN)
PHASE_OPTIONS = [12, 15, 18, 21, 24, 27, 30, 33, 36]
NUM_ACTIONS   = len(PHASE_OPTIONS)

# Arrival rates (vehicles per second per approach)
# Fixed effective NS throughput: BLENDED_SAT * FIXED_GREEN_NS / FIXED_CYCLE
#   Jct-0: 1.62*15 = 24.3 veh/cycle  |  peak NS demand: 0.55*50 = 27.5  --> overflow
#   Jct-1: 1.62*18 = 29.2 veh/cycle  |  peak NS demand: 0.62*55 = 34.1  --> overflow
ARRIVAL_RATES = {
    "normal": {                      # demand < fixed capacity (no congestion)
        "NS": [0.40, 0.44, 0.42],
        "EW": [0.34, 0.38, 0.36],
    },
    "peak": {                        # NS demand > fixed NS capacity  --> queue builds
        "NS": [0.55, 0.62, 0.58],
        "EW": [0.50, 0.56, 0.52],
    },
    "incident": {                    # Junction-1 EW spike (diversion from blocked NS)
        "NS": [0.44, 0.16, 0.52],
        "EW": [0.40, 1.08, 0.46],
    },
}

# Q-learning reward weights
W_DELAY = 0.65
W_QUEUE = 0.35

# ─────────────────────────────────────────────────────────────
#  2.  JUNCTION SIMULATOR  (cycle-based)
# ─────────────────────────────────────────────────────────────
class Junction:
    """
    Models a single signalised junction.
    Each call to step() simulates ONE complete signal cycle.

    Delay accounting (Webster approximation):
      - Residual queue vehicles carry over and each wait ~1 more cycle.
      - Newly served vehicles waited avg cycle/2 (uniform arrival).
    """

    def __init__(self, jid: int, scenario: str):
        self.jid      = jid
        self.scenario = scenario
        self.reset()

    def _rate_ns(self): return ARRIVAL_RATES[self.scenario]["NS"][self.jid]
    def _rate_ew(self): return ARRIVAL_RATES[self.scenario]["EW"][self.jid]

    def reset(self):
        self.queue_ns   = 0.0   # residual NS queue (vehicles)
        self.queue_ew   = 0.0   # residual EW queue (vehicles)
        self.cum_delay  = 0.0   # cumulative vehicle-seconds of delay
        self.cum_served = 0.0   # cumulative vehicles served
        self.n_cycles   = 0

    def step(self, green_ns: float, green_ew: float) -> dict:
        """Simulate one signal cycle; return per-cycle metrics."""
        cycle = float(green_ns + green_ew + AMBER_SEC)

        # ── Arrivals this cycle (Poisson) ─────────────────────
        arr_ns = float(np.random.poisson(self._rate_ns() * cycle))
        arr_ew = float(np.random.poisson(self._rate_ew() * cycle))
        self.queue_ns += arr_ns
        self.queue_ew += arr_ew

        # ── Discharge during green phases ─────────────────────
        cap_ns = BLENDED_SAT * green_ns
        cap_ew = BLENDED_SAT * green_ew

        served_ns = min(self.queue_ns, cap_ns)
        self.queue_ns -= served_ns
        served_ew = min(self.queue_ew, cap_ew)
        self.queue_ew -= served_ew

        served = served_ns + served_ew
        self.cum_served += served

        # ── Delay accumulation ────────────────────────────────
        # Residual queue: each vehicle waits >= 1 more cycle
        residual_delay = (self.queue_ns + self.queue_ew) * cycle
        # Served vehicles: average wait ~ cycle/2 (uniform arrival)
        served_delay   = served * (cycle * 0.5)
        delay = residual_delay + served_delay
        self.cum_delay += delay

        self.n_cycles += 1
        return {
            "queue"   : self.queue_ns + self.queue_ew,
            "queue_ns": self.queue_ns,
            "queue_ew": self.queue_ew,
            "delay"   : delay,
            "served"  : served,
            "cycle"   : cycle,
        }

    # ── Episode-level summary ──────────────────────────────────
    def avg_delay(self) -> float:
        """Average delay per served vehicle (seconds)."""
        return self.cum_delay / (self.cum_served + 1e-9)

    def avg_queue(self) -> float:
        """Average end-of-cycle queue (both directions, vehicles)."""
        if self.n_cycles == 0:
            return 0.0
        return (self.queue_ns + self.queue_ew) / 2.0


# ─────────────────────────────────────────────────────────────
#  3.  CORRIDOR ENVIRONMENT
# ─────────────────────────────────────────────────────────────
class CorridorEnv:
    """
    Three-junction arterial corridor.
    State for RL: per-junction (queue_ns_bin, queue_ew_bin) -- 4 levels each.
    """

    def __init__(self, scenario: str):
        self.scenario  = scenario
        self.junctions = [Junction(j, scenario) for j in range(NUM_JUNCTIONS)]
        self.cycle_idx = 0

    def reset(self):
        for jn in self.junctions:
            jn.reset()
        self.cycle_idx = 0
        return self._state()

    # -- State discretisation ------------------------------------------
    @staticmethod
    def _bin(q: float) -> int:
        if   q <  5:  return 0
        elif q < 15:  return 1
        elif q < 35:  return 2
        else:         return 3

    def _state(self):
        """Returns tuple of per-junction (bin_ns, bin_ew) pairs."""
        return tuple(
            (self._bin(jn.queue_ns), self._bin(jn.queue_ew))
            for jn in self.junctions
        )

    # -- RL step -------------------------------------------------------
    def step_rl(self, actions: list):
        """
        actions: list[int], one per junction (index into PHASE_OPTIONS).
        Returns (next_state, reward, done).
        """
        total_delay = 0.0
        total_queue = 0.0

        for j, jn in enumerate(self.junctions):
            g_ns = float(PHASE_OPTIONS[actions[j]])
            g_ew = max(float(MIN_GREEN),
                       float(FIXED_CYCLE[j]) - g_ns - float(AMBER_SEC))
            # Re-adjust NS if EW was clamped
            g_ns = float(FIXED_CYCLE[j]) - g_ew - float(AMBER_SEC)
            info = jn.step(g_ns, g_ew)
            total_delay += info["delay"]
            total_queue += info["queue"]

        self.cycle_idx += 1
        done   = (self.cycle_idx >= CYCLES_PER_EP)
        reward = -(W_DELAY * total_delay / NUM_JUNCTIONS
                   + W_QUEUE * total_queue / NUM_JUNCTIONS)
        return self._state(), reward, done

    # -- Fixed-Time step -----------------------------------------------
    def step_fixed(self) -> bool:
        """Advance one cycle using fixed-time plans. Returns done flag."""
        for j, jn in enumerate(self.junctions):
            g_ns = float(FIXED_GREEN_NS[j])
            g_ew = float(FIXED_CYCLE[j]) - g_ns - float(AMBER_SEC)
            jn.step(g_ns, g_ew)
        self.cycle_idx += 1
        return self.cycle_idx >= CYCLES_PER_EP

    # -- Episode summary -----------------------------------------------
    def metrics(self) -> dict:
        return {
            "avg_delay": float(np.mean([jn.avg_delay() for jn in self.junctions])),
            "avg_queue": float(np.mean([jn.avg_queue() for jn in self.junctions])),
        }


# ─────────────────────────────────────────────────────────────
#  4.  FIXED-TIME RUNNER
# ─────────────────────────────────────────────────────────────
def run_fixed(scenario: str, n_eps: int = NUM_EPISODES):
    delays, queues = [], []
    for _ in range(n_eps):
        env  = CorridorEnv(scenario)
        env.reset()
        done = False
        while not done:
            done = env.step_fixed()
        m = env.metrics()
        delays.append(m["avg_delay"])
        queues.append(m["avg_queue"])
    return np.array(delays), np.array(queues)


# ─────────────────────────────────────────────────────────────
#  5.  Q-LEARNING AGENT
# ─────────────────────────────────────────────────────────────
class QAgent:
    """
    Independent Q-learners (one Q-table per junction).
    Local state: (queue_ns_bin, queue_ew_bin)  -- 4x4 = 16 states.
    Action     : index into PHASE_OPTIONS       -- 9 choices.
    Reward     : shared global reward.
    """

    def __init__(self,
                 alpha: float = 0.12,
                 gamma: float = 0.90,
                 eps0:  float = 1.00,
                 eps_min:   float = 0.05,
                 eps_decay: float = 0.990):
        self.alpha     = alpha
        self.gamma     = gamma
        self.eps       = eps0
        self.eps_min   = eps_min
        self.eps_decay = eps_decay
        # One Q-table per junction: state -> Q-values array
        self.Q = [defaultdict(lambda: np.zeros(NUM_ACTIONS))
                  for _ in range(NUM_JUNCTIONS)]

    def act(self, states) -> list:
        """Epsilon-greedy action selection (per junction)."""
        actions = []
        for j in range(NUM_JUNCTIONS):
            if random.random() < self.eps:
                actions.append(random.randrange(NUM_ACTIONS))
            else:
                actions.append(int(np.argmax(self.Q[j][states[j]])))
        return actions

    def learn(self, states, actions, reward, next_states):
        """Q-update for all junctions; then decay epsilon."""
        for j in range(NUM_JUNCTIONS):
            s, a, ns = states[j], actions[j], next_states[j]
            best_next = np.max(self.Q[j][ns])
            td_error  = reward + self.gamma * best_next - self.Q[j][s][a]
            self.Q[j][s][a] += self.alpha * td_error
        self.eps = max(self.eps_min, self.eps * self.eps_decay)


def run_rl(scenario: str, n_eps: int = NUM_EPISODES):
    agent = QAgent()
    delays, queues = [], []

    for _ in range(n_eps):
        env    = CorridorEnv(scenario)
        states = env.reset()
        done   = False

        while not done:
            actions               = agent.act(states)
            next_states, r, done  = env.step_rl(actions)
            agent.learn(states, actions, r, next_states)
            states                = next_states

        m = env.metrics()
        delays.append(m["avg_delay"])
        queues.append(m["avg_queue"])

    return np.array(delays), np.array(queues)


# ─────────────────────────────────────────────────────────────
#  6.  UTILITIES
# ─────────────────────────────────────────────────────────────
def smooth(arr: np.ndarray, w: int = 18) -> np.ndarray:
    k = np.ones(w) / w
    p = np.pad(arr, (w // 2, w // 2), mode="edge")
    return np.convolve(p, k, mode="valid")[: len(arr)]


def pct_reduction(a: np.ndarray, b: np.ndarray, last: int = 50) -> float:
    fa = float(np.mean(a[-last:]))
    fb = float(np.mean(b[-last:]))
    return 100.0 * (fa - fb) / (fa + 1e-9) if fa > 1e-6 else 0.0


# ─────────────────────────────────────────────────────────────
#  7.  PLOTTING
# ─────────────────────────────────────────────────────────────
SCENARIOS = ["normal", "peak", "incident"]
SCN_LABEL = {"normal": "Normal", "peak": "Peak Hour", "incident": "Incident"}

C_FIXED_SM  = "#4A90D9"   # steel blue  (fixed smoothed)
C_FIXED_RAW = "#B0C4DE"   # light steel (fixed raw)
C_RL_SM     = "#E07B39"   # burnt orange (rl smoothed)
C_RL_RAW    = "#F4A460"   # sandy brown  (rl raw)
C_IMPROV    = "#2ECC71"   # emerald green (improvement band)
BG_FIG      = "#0D1117"
BG_AX       = "#161B27"
COL_SPINE   = "#3A4560"
COL_TEXT    = "#A0A8B8"


def _dark_ax(ax):
    ax.set_facecolor(BG_AX)
    ax.tick_params(colors="white", labelsize=7.5)
    for sp in ax.spines.values():
        sp.set_color(COL_SPINE)
    ax.xaxis.label.set_color(COL_TEXT)
    ax.yaxis.label.set_color(COL_TEXT)


def plot_results(results: dict, out: str = "traffic_simulation_results.png"):
    eps = np.arange(1, NUM_EPISODES + 1)

    fig = plt.figure(figsize=(20, 24), facecolor=BG_FIG)
    gs  = gridspec.GridSpec(4, 3, figure=fig,
                            hspace=0.50, wspace=0.36,
                            top=0.94, bottom=0.05,
                            left=0.07, right=0.97)

    # ── Main title ────────────────────────────────────────────
    fig.text(0.5, 0.975,
             "Chennai Arterial Corridor  --  3-Junction Traffic Signal Simulation",
             ha="center", va="top", fontsize=16, fontweight="bold", color="white")
    fig.text(0.5, 0.950,
             ("Fixed-Time Baseline  vs.  Q-Learning Adaptive Controller   |"
              "   70% Two-Wheeler Mixed Traffic   |   200 Episodes"),
             ha="center", va="top", fontsize=10.5, color=COL_TEXT)

    # ── Row 0: Summary Bar Chart ──────────────────────────────
    ax_bar = fig.add_subplot(gs[0, :])
    x       = np.arange(len(SCENARIOS))
    bw      = 0.30
    f_means = [np.mean(results[s]["fd"][-50:]) for s in SCENARIOS]
    r_means = [np.mean(results[s]["rd"][-50:]) for s in SCENARIOS]
    reds    = [pct_reduction(results[s]["fd"], results[s]["rd"]) for s in SCENARIOS]

    bars_f = ax_bar.bar(x - bw / 2, f_means, bw,
                        label="Fixed-Time",  color=C_FIXED_SM,
                        alpha=0.88, edgecolor="white", linewidth=0.6)
    bars_r = ax_bar.bar(x + bw / 2, r_means, bw,
                        label="Q-Learning RL", color=C_RL_SM,
                        alpha=0.88, edgecolor="white", linewidth=0.6)

    for i, (bf, br, red) in enumerate(zip(bars_f, bars_r, reds)):
        ax_bar.text(bf.get_x() + bf.get_width() / 2, bf.get_height() + 1.5,
                    f"{bf.get_height():.0f}s",
                    ha="center", va="bottom", fontsize=9, color="#A0C8FF")
        ax_bar.text(br.get_x() + br.get_width() / 2, br.get_height() + 1.5,
                    f"{br.get_height():.0f}s",
                    ha="center", va="bottom", fontsize=9, color="#FFCB80")
        ax_bar.annotate(
            f"down {red:.0f}% reduction",
            xy=(x[i], max(f_means[i], r_means[i]) + 14),
            ha="center", va="bottom", fontsize=9.5,
            color=C_IMPROV, fontweight="bold")

    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels([SCN_LABEL[s] for s in SCENARIOS],
                           fontsize=11, color="white")
    ax_bar.set_ylabel("Avg Delay per Vehicle (s)  [last 50 episodes]",
                      color=COL_TEXT, fontsize=9.5)
    ax_bar.set_title("Summary: Average Vehicle Delay by Scenario & Controller",
                     color="white", fontsize=12, pad=10)
    ax_bar.legend(fontsize=9.5, facecolor="#1C2333",
                  labelcolor="white", edgecolor=COL_SPINE)
    _dark_ax(ax_bar)

    # ── Rows 1-3: Per-Scenario Detail (Delay / Queue / Improvement) ──
    for col, scn in enumerate(SCENARIOS):
        fd, rd = results[scn]["fd"], results[scn]["rd"]
        fq, rq = results[scn]["fq"], results[scn]["rq"]

        # -- Delay (row 1) ---
        ax_d = fig.add_subplot(gs[1, col])
        ax_d.plot(eps, fd, color=C_FIXED_RAW, alpha=0.20, lw=0.8)
        ax_d.plot(eps, smooth(fd), color=C_FIXED_SM, lw=1.9,
                  label="Fixed-Time")
        ax_d.plot(eps, rd, color=C_RL_RAW, alpha=0.20, lw=0.8)
        ax_d.plot(eps, smooth(rd), color=C_RL_SM, lw=1.9,
                  label="Q-Learning RL")
        ax_d.set_title(f"{SCN_LABEL[scn]}  --  Avg Delay / Vehicle",
                       color="white", fontsize=9.5)
        ax_d.set_xlabel("Episode", color=COL_TEXT, fontsize=8.5)
        ax_d.set_ylabel("Delay  (s / vehicle)", color=COL_TEXT, fontsize=8.5)
        ax_d.legend(fontsize=8, facecolor="#1C2333",
                    labelcolor="white", edgecolor=COL_SPINE)
        _dark_ax(ax_d)

        # -- Queue (row 2) ---
        ax_q = fig.add_subplot(gs[2, col])
        ax_q.plot(eps, fq, color=C_FIXED_RAW, alpha=0.20, lw=0.8)
        ax_q.plot(eps, smooth(fq), color=C_FIXED_SM, lw=1.9,
                  label="Fixed-Time")
        ax_q.plot(eps, rq, color=C_RL_RAW, alpha=0.20, lw=0.8)
        ax_q.plot(eps, smooth(rq), color=C_RL_SM, lw=1.9,
                  label="Q-Learning RL")
        ax_q.set_title(f"{SCN_LABEL[scn]}  --  Avg Queue Length / Cycle",
                       color="white", fontsize=9.5)
        ax_q.set_xlabel("Episode", color=COL_TEXT, fontsize=8.5)
        ax_q.set_ylabel("Queue  (vehicles)", color=COL_TEXT, fontsize=8.5)
        ax_q.legend(fontsize=8, facecolor="#1C2333",
                    labelcolor="white", edgecolor=COL_SPINE)
        _dark_ax(ax_q)

        # -- Improvement band (row 3) ---
        ax_i = fig.add_subplot(gs[3, col])
        safe_fd  = np.where(fd > 1e-6, fd, 1e-6)
        improv   = (fd - rd) / safe_fd * 100.0
        s_improv = smooth(improv)
        ax_i.fill_between(eps, 0, s_improv, alpha=0.25, color=C_IMPROV)
        ax_i.plot(eps, s_improv, color=C_IMPROV, lw=1.9)
        ax_i.axhline(0, color=COL_SPINE, lw=0.9, ls="--")
        ax_i.set_title(f"{SCN_LABEL[scn]}  --  Delay Improvement (RL vs Fixed)",
                       color="white", fontsize=9.5)
        ax_i.set_xlabel("Episode", color=COL_TEXT, fontsize=8.5)
        ax_i.set_ylabel("Improvement  (%)", color=COL_TEXT, fontsize=8.5)
        _dark_ax(ax_i)

    # ── Annotations: vertical improvement lines on delay plots ───────
    # (already visible via fill_between above)

    plt.savefig(out, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"\n[SAVED] Figure -> {out}")


# ─────────────────────────────────────────────────────────────
#  8.  MAIN ENTRY POINT
# ─────────────────────────────────────────────────────────────
def main():
    sep = "=" * 66
    print(sep)
    print("  Chennai Arterial Corridor - Traffic Signal Simulation")
    print(sep)

    # Quick sanity: show effective capacities vs peak demand
    print("\n  Model Parameters")
    print(f"    Blended saturation flow : {BLENDED_SAT:.2f} veh/s")
    print(f"    Cycle lengths (s)       : {FIXED_CYCLE}")
    print(f"    Fixed NS green (s)      : {FIXED_GREEN_NS}")
    for j in range(NUM_JUNCTIONS):
        cap_ns = BLENDED_SAT * FIXED_GREEN_NS[j]
        cap_ew = BLENDED_SAT * (FIXED_CYCLE[j] - FIXED_GREEN_NS[j] - AMBER_SEC)
        dem_ns_pk = ARRIVAL_RATES["peak"]["NS"][j] * FIXED_CYCLE[j]
        dem_ew_pk = ARRIVAL_RATES["peak"]["EW"][j] * FIXED_CYCLE[j]
        print(f"    Jct-{j}  NS cap={cap_ns:.1f} | peak demand={dem_ns_pk:.1f}"
              f"  EW cap={cap_ew:.1f} | peak demand={dem_ew_pk:.1f}  "
              f"  [overflow={'YES' if dem_ns_pk > cap_ns else 'no'}]")

    results = {}

    for scn in SCENARIOS:
        print(f"\n{'─'*66}")
        print(f"  Scenario: {SCN_LABEL[scn]}")
        print(f"{'─'*66}")

        print(f"  Running Fixed-Time controller  ({NUM_EPISODES} episodes) ...")
        fd, fq = run_fixed(scn)
        fd_last = np.mean(fd[-50:])
        fq_last = np.mean(fq[-50:])
        print(f"    -> avg delay (last 50): {fd_last:7.1f} s/veh  |"
              f"  avg queue: {fq_last:6.1f} veh")

        print(f"  Running Q-Learning RL agent    ({NUM_EPISODES} episodes) ...")
        rd, rq = run_rl(scn)
        rd_last = np.mean(rd[-50:])
        rq_last = np.mean(rq[-50:])
        print(f"    -> avg delay (last 50): {rd_last:7.1f} s/veh  |"
              f"  avg queue: {rq_last:6.1f} veh")

        red = pct_reduction(fd, rd)
        print(f"  Delay reduction versus fixed: {red:.1f}%")

        results[scn] = dict(fd=fd, fq=fq, rd=rd, rq=rq)

    # ── Generate comparison plot ──────────────────────────────────────
    plot_results(results)

    # ── Console summary table ─────────────────────────────────────────
    print("\n" + sep)
    print(f"  {'Scenario':<12}  {'Fixed Delay':>12}  {'RL Delay':>10}  "
          f"{'Reduction':>12}  {'Interpretation':<30}")
    print("-" * 66)
    for scn in SCENARIOS:
        fd_m = np.mean(results[scn]["fd"][-50:])
        rd_m = np.mean(results[scn]["rd"][-50:])
        red  = pct_reduction(results[scn]["fd"], results[scn]["rd"])
        note = ("No congestion" if fd_m < 2
                else ("RL adapts phase split" if red > 50
                      else "Marginal improvement"))
        print(f"  {SCN_LABEL[scn]:<12}  {fd_m:>10.1f}s  {rd_m:>8.1f}s  "
              f"{red:>10.1f}%  {note:<30}")
    print(sep)
    print("\nSimulation complete.")


if __name__ == "__main__":
    main()
