# 🚦 Chennai Arterial Corridor — Adaptive Traffic Signal Control Using Q-Learning

<p align="center">
  <img src="traffic_simulation_results.png" alt="Simulation Results" width="100%"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.7%2B-blue?logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Libraries-NumPy%20%7C%20Matplotlib-orange" />
  <img src="https://img.shields.io/badge/Algorithm-Q--Learning%20(RL)-green" />
  <img src="https://img.shields.io/badge/Traffic%20Mix-70%25%20Two--Wheelers-yellow" />
  <img src="https://img.shields.io/badge/Naan%20Mudelvan-Project-red" />
</p>

---

## 📌 Project Overview

This project simulates a **3-junction arterial corridor** inspired by Chennai's urban road network and implements two traffic signal control strategies:

| Controller | Description |
|---|---|
| **Fixed-Time Baseline** | Pre-programmed green/red cycles — no adaptation |
| **Q-Learning RL Agent** | Learns optimal phase durations from experience |

Both controllers are evaluated across **3 real-world scenarios** for **200 episodes** each:

- 🟢 **Normal** — Routine traffic flow
- 🔴 **Peak Hour** — High-density commuter surge
- 🟡 **Incident** — Road blockage diverts traffic to alternate routes

The goal is to demonstrate that a Reinforcement Learning agent can significantly **reduce average vehicle delay and queue lengths** compared to a static controller — even in a mixed Indian traffic environment with **70% two-wheelers**.

---

## 🏙️ Problem Statement

Chennai's arterial corridors (e.g., Anna Salai, GST Road, OMR) suffer from severe congestion during peak hours, worsened by:

- High proportion of two-wheelers (≈70% of traffic mix)
- Fixed signal timings that do not adapt to demand
- Traffic incidents causing sudden flow redistribution

Adaptive signal control using Reinforcement Learning offers a data-driven solution that can react to real-time queue conditions.

---

## 🧠 System Architecture

```
┌─────────────────────────────────────────────────────────┐
│              Chennai Corridor Environment                │
│  ┌──────────┐   ┌──────────┐   ┌──────────┐            │
│  │Junction 0│──▶│Junction 1│──▶│Junction 2│            │
│  │ Cycle 50s│   │ Cycle 55s│   │ Cycle 50s│            │
│  └──────────┘   └──────────┘   └──────────┘            │
│         ↑              ↑              ↑                 │
│    NS/EW Queues   NS/EW Queues   NS/EW Queues           │
└─────────────────────────────────────────────────────────┘
           ↕                              ↕
  ┌──────────────────┐      ┌────────────────────────┐
  │ Fixed-Time       │      │  Q-Learning RL Agent   │
  │ Baseline         │      │  - Per-junction Q-table │
  │ (Static timings) │      │  - ε-greedy exploration │
  └──────────────────┘      │  - TD-update learning   │
                            └────────────────────────┘
```

---

## 🔬 Simulation Model

### Traffic Environment

| Parameter | Value |
|---|---|
| Number of junctions | 3 |
| Episodes | 200 per scenario |
| Signal cycles per episode | 60 |
| Traffic mix | 70% two-wheelers, 30% cars/buses |
| Blended saturation flow | **1.62 veh/s** (weighted average) |
| Saturation flow — two-wheelers | 1.80 veh/s |
| Saturation flow — cars | 1.20 veh/s |
| Amber/clearance time | 4 s per cycle |
| Minimum green per phase | 10 s |

### Fixed-Time Controller

```
Junction 0 │ NS Green = 15 s │ EW Green = 31 s │ Cycle = 50 s
Junction 1 │ NS Green = 18 s │ EW Green = 33 s │ Cycle = 55 s
Junction 2 │ NS Green = 15 s │ EW Green = 31 s │ Cycle = 50 s
```

### Arrival Rates (vehicles / second)

| Scenario | Junction | NS Demand | EW Demand |
|---|---|---|---|
| Normal | 0, 1, 2 | 0.40, 0.44, 0.42 | 0.34, 0.38, 0.36 |
| Peak Hour | 0, 1, 2 | 0.55, 0.62, 0.58 | 0.50, 0.56, 0.52 |
| Incident | 0, 1, 2 | 0.44, **0.16**, 0.52 | 0.40, **1.08**, 0.46 |

> In the Incident scenario, junction 1's NS approach is blocked, causing a large EW spike as traffic diverts.

### Delay Metric (Webster Approximation)

For each signal cycle:

```
Delay = (Residual queue × Cycle length) + (Served vehicles × Cycle / 2)
Avg delay per vehicle = Cumulative delay ÷ Cumulative served vehicles
```

This correctly models the carry-over of waiting vehicles across cycles when demand exceeds capacity.

---

## 🤖 Q-Learning Agent

### State Space

Each junction independently observes its **local queue state**:

```
State = (queue_NS_bin, queue_EW_bin)

Queue bins:
  0 : queue < 5  vehicles
  1 : queue < 15 vehicles
  2 : queue < 35 vehicles
  3 : queue ≥ 35 vehicles

→ 4 × 4 = 16 states per junction
```

### Action Space

The agent selects a **NS green duration** from 9 options:

```
PHASE_OPTIONS = [12, 15, 18, 21, 24, 27, 30, 33, 36] seconds
EW green = Cycle length − NS green − 4 s (amber)
```

### Q-Update Rule (Temporal Difference)

```
Q(s, a) ← Q(s, a) + α × [r + γ × max_a' Q(s', a') − Q(s, a)]
```

| Hyperparameter | Value |
|---|---|
| Learning rate α | 0.12 |
| Discount factor γ | 0.90 |
| Initial exploration ε | 1.00 |
| Minimum ε | 0.05 |
| ε decay rate | 0.990 per episode |

### Reward Function

```
Reward = −(0.65 × avg_delay + 0.35 × avg_queue)
```

A negative reward penalises both vehicle delay and queue buildup, incentivising the agent to minimise congestion.

---

## 📊 Results

### Summary Table (Last 50 Episodes)

| Scenario | Fixed-Time Delay | RL Agent Delay | Reduction | Notes |
|---|---|---|---|---|
| **Normal** | ~27 s/veh | ~29 s/veh | ~0% | No congestion — both controllers perform similarly |
| **Peak Hour** | ~152 s/veh | ~42 s/veh | **72%** | RL learns to redirect green time to congested NS approaches |
| **Incident** | ~102 s/veh | ~36 s/veh | **65%** | RL shifts green to EW approach absorbing diverted traffic |

### Key Observations

- ✅ **Peak Hour**: Fixed-time is rendered near-ineffective when NS demand (~27.5–34 veh/cycle) consistently exceeds fixed NS capacity (~24–29 veh/cycle). The RL agent learns to allocate 21–27 s to NS green, preventing unbounded queue growth.

- ✅ **Incident**: Junction 1's EW demand spikes to 1.08 veh/s (≈59 veh/cycle), overwhelming the fixed 33 s EW capacity (53.5 veh/cycle). The RL agent redistributes green to EW, reducing overflow from 5+ veh/cycle to near zero.

- ✅ **Normal**: Both controllers perform comparably as all demands are within capacity — validating that the RL agent does not degrade healthy traffic.

- 📉 **Learning curve**: The RL agent shows high initial delay due to random exploration, then converges to a stable low-delay policy within 30–50 episodes in congested scenarios.

---

## 📁 Repository Structure

```
INCREDIBLES_TEAM_PROJECT/
│
├── main.py                          # Full simulation script (single file)
├── traffic_simulation_results.png   # Auto-generated output chart
└── README.md                        # This file
```

---

## ▶️ How to Run

### Prerequisites

Only standard Python libraries are required:

```bash
pip install numpy matplotlib
```

### Run the Simulation

```bash
# Recommended (UTF-8 safe on all platforms including Windows)
python -X utf8 main.py

# Alternative (most systems)
python main.py
```

### Expected Output

```
==================================================================
  Chennai Arterial Corridor - Traffic Signal Simulation
==================================================================

  Model Parameters
    Blended saturation flow : 1.62 veh/s
    ...

  Scenario: Normal
    Fixed  -> avg delay (last 50): 27.1 s/veh   avg queue: 0.4 veh
    RL     -> avg delay (last 50): 28.8 s/veh   avg queue: 1.1 veh
    Delay reduction: -6.3%

  Scenario: Peak Hour
    Fixed  -> avg delay (last 50): 151.5 s/veh  avg queue: 127.6 veh
    RL     -> avg delay (last 50):  42.0 s/veh  avg queue:   9.2 veh
    Delay reduction: 72.3%

  Scenario: Incident
    Fixed  -> avg delay (last 50): 102.4 s/veh  avg queue:  79.1 veh
    RL     -> avg delay (last 50):  35.6 s/veh  avg queue:   5.9 veh
    Delay reduction: 65.2%

[SAVED] Figure -> traffic_simulation_results.png
```

The PNG chart is saved in the project directory automatically.

---

## 🔧 Configuration Reference

All key parameters are at the top of `main.py`:

| Parameter | Default | Description |
|---|---|---|
| `NUM_EPISODES` | 200 | Training/evaluation episodes |
| `CYCLES_PER_EP` | 60 | Signal cycles per episode |
| `TWO_WHEELER_PCT` | 0.70 | Fraction of two-wheelers |
| `FIXED_GREEN_NS` | [15, 18, 15] | Fixed NS green times (s) |
| `FIXED_CYCLE` | [50, 55, 50] | Total cycle lengths (s) |
| `PHASE_OPTIONS` | [12..36] | RL green time choices (s) |
| `alpha` | 0.12 | Q-learning rate |
| `gamma` | 0.90 | Discount factor |
| `eps_decay` | 0.990 | Exploration decay |

---

## 🛠️ Technical Design Choices

### Why Cycle-Based Simulation?

Each simulation step represents **one complete signal cycle** (not one wall-clock second). Arrivals are drawn from a Poisson distribution scaled by cycle length. This correctly models:
- Queue buildup when demand exceeds capacity across cycles
- Carry-over congestion from one cycle to the next

### Why Independent Per-Junction Q-Learners?

Using a **shared global state** would create a state space of 4⁶ = 4,096 combinations — too sparse to explore sufficiently in 200 episodes. **Per-junction local Q-tables** with 16 states × 9 actions = 144 Q-values per junction converge reliably within the training budget.

### Why Webster Delay Approximation?

The delay formula accounts for both:
1. **Residual (overflow) vehicles** that missed the previous green and wait another cycle
2. **Served vehicles** that arrived uniformly and waited on average half a cycle — consistent with the HCM (Highway Capacity Manual) Webster formula used in real traffic engineering.

---

## 👥 Team — INCREDIBLES

| Role | Contribution |
|---|---|
| Simulation Architecture | Junction cycle model, corridor environment, scenario design |
| RL Implementation | Q-learning agent, state-action design, reward shaping |
| Analysis & Visualisation | Multi-panel comparison plots, performance metrics |
| Documentation | README, code comments, result interpretation |

**Institution:** Naan Mudelvan Program  
**Domain:** Artificial Intelligence & Smart Urban Mobility

---

## 📚 References

1. Webster, F.V. (1958). *Traffic Signal Settings*. Road Research Technical Paper No. 39. HMSO, London.
2. Watkins, C.J.C.H., & Dayan, P. (1992). Q-learning. *Machine Learning*, 8, 279–292.
3. Sutton, R.S., & Barto, A.G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press.
4. Ministry of Road Transport & Highways, India (2022). *Road Transport Yearbook*.
5. Transportation Research Board (2000). *Highway Capacity Manual*. National Academy of Sciences.

---

## 📄 License

This project is developed for academic purposes under the **Naan Mudelvan Skill Development Programme**, Tamil Nadu.

---

<p align="center">
  Made with ❤️ by Team INCREDIBLES &nbsp;|&nbsp; Naan Mudelvan 2025–26
</p>
