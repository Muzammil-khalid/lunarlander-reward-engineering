# 🚀 LunarLander-v3: Reward Shaping, Reward Hacking & Eco-Fuel Landing

An experimental Reinforcement Learning project exploring how **reward engineering** can dramatically change an AI agent's behavior in Gymnasium's `LunarLander-v3` environment using Proximal Policy Optimization (**PPO**).

By modifying only the reward function while keeping the PPO architecture and training duration consistent (500,000 timesteps), this project demonstrates five different agent behaviors:

1. **Random Agent:** Establishing a baseline using random actions.
2. **PPO Baseline:** Learning to land using the default reward function.
3. **Reward Hacking:** Discovering an unintended reward loophole that encourages hovering instead of landing.
4. **Reward Fixing:** Eliminating the hovering exploit through improved reward shaping.
5. **Eco-Fuel Landing:** Encouraging fuel-efficient descent and precise two-leg touchdowns through action penalties and landing bonuses.

The central lesson:

**An AI agent optimizes the reward function you give it, not necessarily the objective you intended.**

---

## 📊 Benchmark Results

All five agents were evaluated using the original, unmodified `LunarLander-v3` environment.

**Experimental Configuration:**
- Algorithm: Stable-Baselines3 PPO
- Policy: `MlpPolicy`
- Training: 500,000 timesteps per PPO model
- Evaluation: 20 episodes per model
- Terrain seeds: `100–119`
- Success threshold: Episode score >= 200
- Evaluation: Deterministic policy predictions for trained agents

![LunarLander Benchmark Results](benchmark_table.png)

| Model | Avg Score | Main Fires | Side Fires | Solved % |
|:---|---:|---:|---:|---:|
| **1. Random (Untrained)** | -175.88 | 23.6 | 43.5 | 0% |
| **2. PPO Baseline** | 121.97 | 287.0 | 139.0 | 35% |
| **3. Reward-Hacked (Hover)** | -69.84 | 503.6 | 256.9 | 0% |
| **4. Fixed Reward** | 149.40 | 149.1 | 87.0 | 65% |
| **5. Eco-Fuel (Suicide Burn)** | **240.54** | **73.5** | **37.6** | **85%** |

*All metrics are averages across 20 evaluation episodes using the same terrain seeds.*

### Baseline vs. Eco-Fuel

| Metric | PPO Baseline | Eco-Fuel | Improvement |
|:---|---:|---:|---:|
| Average Score | 121.97 | **240.54** | +97.2% |
| Main Engine Activations | 287.0 | **73.5** | 74.4% fewer |
| Side Thruster Activations | 139.0 | **37.6** | 72.9% fewer |
| Solve Rate | 35% | **85%** | +50 percentage points |

The Eco-Fuel agent achieves approximately **3.9× fewer main engine activations** while increasing the percentage of episodes scoring at least 200 points from 35% to 85%.

*Engine activations are used as a proxy for fuel usage, not as a direct measurement of fuel consumption.*

---

## 🧠 The Five Experiments Explained

### 1. Random Agent (`1_Program.py`)

A sanity-check experiment that samples random actions from the environment's discrete action space.

Its purpose is to explore:
- LunarLander environment physics.
- Observation vectors (`obs`).
- Available engine actions.
- Episode termination and truncation.

This establishes a reference point for evaluating learned policies.

### 2. PPO Baseline (`2_train.py`, `3_record.py`)

The first learned agent uses the default `LunarLander-v3` reward function.

**Configuration:**
- Algorithm: PPO
- Policy: `MlpPolicy`
- Training: 500,000 timesteps
- Reward: Default environment reward

**Results:**
- Average score: `121.97`
- Main engine activations: `287.0`
- Solve rate: `35%`

The baseline learns to land in some episodes but uses the main engine relatively frequently.

### 3. Reward Hacking: The Hover Exploit (`4_reward_hack.py`)

To encourage stability, I introduced a custom `HoverHackWrapper`.

It adds a `+1.0` reward bonus at every timestep when:
- The lander remains nearly upright (`tilt < 0.1`).
- Absolute vertical speed remains below `0.1`.

**The unintended consequence:**

Instead of learning to land, the agent discovers that maintaining a stable hover is a profitable strategy.

It repeatedly collects the stability bonus while remaining airborne until the episode ends or gets truncated.

**Results:**
- Average score: `-69.84`
- Main engine activations: `503.6`
- Solve rate: `0%`

The reward function encourages stability but fails to properly incentivize task completion.

This is a practical demonstration of reward hacking.

### 4. Fixing the Reward Function (`5_reward_fixed.py`)

To eliminate the hovering loophole, I replaced the stability bonus with a more goal-oriented reward function.

The `FixedRewardWrapper` introduces:

**Time Penalty:**
- `-0.05` per timestep.

**Descent Reward:**
- Rewards downward progress using `height_change * 10.0`.
- Applies the reward only when the lander remains relatively upright (`tilt < 0.2`).

**Results:**
- Average score: `149.40`
- Main engine activations: `149.1`
- Solve rate: `65%`

The agent learns to make progress toward the landing objective instead of exploiting a stationary hovering condition.

### 5. Eco-Fuel Landing: The Suicide Burn Experiment (`6_eco_fuel.py`)

Inspired by the fuel-efficient landing concept behind SpaceX Falcon 9 recovery operations, this experiment introduces the `SuicideBurnWrapper`.

The objective is to encourage the agent to conserve engine activations while achieving a controlled touchdown.

**Custom Reward Components:**

**Main Engine Penalty**
- `-0.40` for every main engine activation.

**Side Thruster Penalty**
- `-0.10` for every side thruster activation.

**Time Penalty**
- `-0.05` per timestep.

**Precision Touchdown Bonus**

A one-time `+100.0` reward is granted when:
- Both landing legs touch the ground (`obs[6] == 1.0` and `obs[7] == 1.0`).
- Absolute vertical speed is below `0.15`.
- The touchdown bonus has not already been awarded during the episode.

**Results:**
- Average score: `240.54`
- Main engine activations: `73.5`
- Side thruster activations: `37.6`
- Solve rate: `85%`

The resulting policy demonstrates substantially lower engine usage while achieving the highest average score and solve rate among the five experiments.

---

## 🛠️ Installation & Usage

### Prerequisites

Python 3.9+ is recommended.

Install the required libraries:

```bash
pip install "gymnasium[box2d]" stable-baselines3 matplotlib
```

### Run the Experiments

Execute the scripts from the project directory.

```bash
# 1. Explore the environment using random actions
python 1_Program.py

# 2. Train the baseline PPO agent
python 2_train.py

# 3. Record a baseline landing
python 3_record.py

# 4. Train the reward-hacked hovering agent
python 4_reward_hack.py

# 5. Train the fixed-reward agent
python 5_reward_fixed.py

# 6. Train the Eco-Fuel agent
python 6_eco_fuel.py

# 7. Benchmark all trained agents
python benchmark.py

# 8. Watch five live Eco-Fuel landing attempts
python watch_eco.py
```

**Note:** Train the baseline before running scripts that load its saved model. The benchmark script also requires the trained model files.

---

## 📁 Project Structure

```text
rocket-ai/
│
├── 1_Program.py          # Random agent and environment exploration
├── 2_train.py            # Baseline PPO training
├── 3_record.py           # Baseline landing video recording
├── 4_reward_hack.py      # Reward hacking and hovering exploit
├── 5_reward_fixed.py     # Improved reward shaping
├── 6_eco_fuel.py         # Fuel-taxed landing reward wrapper
│
├── watch_eco.py          # Live Eco-Fuel agent playback
├── benchmark.py          # Standardized model evaluation
├── render_benchmark.py   # Benchmark visualization generator
│
└── benchmark_table.png   # Benchmark comparison chart
```

---

## 💡 Key Takeaways

This project demonstrates three important Reinforcement Learning concepts:

1. **Reward Hacking:** An agent can exploit unintended incentives instead of completing the intended task.
2. **Reward Shaping:** Carefully designed intermediate rewards can guide an agent toward better behavior.
3. **Reward-Objective Alignment:** Optimizing a metric is not necessarily the same as achieving the actual objective.

A seemingly small modification to the reward function can fundamentally change how an intelligent agent behaves.

**The algorithm does not understand your intentions. It optimizes the incentives you provide.**

---

## 📌 Technologies Used

- Python (3.12.10)
- Gymnasium
- Stable-Baselines3
- Proximal Policy Optimization (PPO)
- Box2D
- Matplotlib
- Reinforcement Learning
- Reward Engineering

