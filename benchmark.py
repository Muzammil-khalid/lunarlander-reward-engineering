import os
import gymnasium as gym
from stable_baselines3 import PPO

# Set to True if you want to watch the pop-up window (slower),
# or False to run 20 episodes per model in a few seconds!
WATCH_LIVE = False
NUM_EPISODES = 500

models_to_test = [
    ("1. Random (Untrained)", None),
    ("2. PPO Baseline", "ppo_lunar_baseline"),
    ("3. Reward-Hacked (Hover)", "ppo_lunar_hacked"),
    ("4. Fixed Reward", "ppo_lunar_fixed"),
    ("5. Eco-Fuel (Suicide Burn)", "ppo_lunar_ecofuel"),
]

render_mode = "human" if WATCH_LIVE else None
env = gym.make("LunarLander-v3", render_mode=render_mode)

results = []

for label, model_path in models_to_test:
    # Skip gracefully if a model file hasn't been saved
    if model_path is not None and not os.path.exists(f"{model_path}.zip"):
        print(f"Skipping {label} ({model_path}.zip not found)")
        continue

    model = PPO.load(model_path) if model_path else None
    scores = []
    main_fires_list = []
    side_fires_list = []
    solved_count = 0

    print(f"Testing {label} across {NUM_EPISODES} episodes...")

    for ep in range(NUM_EPISODES):
        obs, info = env.reset(seed=100 + ep)  # Same terrain seeds for a fair comparison
        ep_score = 0
        main_fires = 0
        side_fires = 0

        while True:
            if model is None:
                action = env.action_space.sample()
            else:
                action, _ = model.predict(obs, deterministic=True)

            if action == 2:
                main_fires += 1
            elif action in (1, 3):
                side_fires += 1

            obs, reward, terminated, truncated, info = env.step(action)
            ep_score += reward

            if terminated or truncated:
                scores.append(ep_score)
                main_fires_list.append(main_fires)
                side_fires_list.append(side_fires)
                if ep_score >= 200:
                    solved_count += 1
                break

    results.append({
        "name": label,
        "avg_score": sum(scores) / len(scores),
        "avg_main": sum(main_fires_list) / len(main_fires_list),
        "avg_side": sum(side_fires_list) / len(side_fires_list),
        "win_rate": (solved_count / len(scores)) * 100,
    })

env.close()

print("\n" + "=" * 78)
print(f"{'MODEL':<28} | {'AVG SCORE':>10} | {'MAIN FIRES':>10} | {'SIDE FIRES':>10} | {'SOLVED %':>8}")
print("-" * 78)
for r in results:
    print(f"{r['name']:<28} | {r['avg_score']:>10.2f} | {r['avg_main']:>10.1f} | {r['avg_side']:>10.1f} | {r['win_rate']:>7.0f}%")
print("=" * 78)
