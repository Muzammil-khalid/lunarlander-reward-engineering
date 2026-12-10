import gymnasium as gym
from stable_baselines3 import PPO

# render_mode="human" opens the live pop-up game window
env = gym.make("LunarLander-v3", render_mode="human")

# Load your already-trained Eco-Fuel model
model = PPO.load("ppo_lunar_ecofuel")

scores = []
all_main_fires = []
num_episodes = 50

# Watch 5 live landings in a row
for episode in range(1, num_episodes + 1):
    obs, info = env.reset()
    total_score = 0
    main_fires = 0

    while True:
        action, _ = model.predict(obs, deterministic=True)
        if action == 2:
            main_fires += 1

        obs, reward, terminated, truncated, info = env.step(action)
        total_score += reward

        if terminated or truncated:
            scores.append(total_score)
            all_main_fires.append(main_fires)
            print(f"Landing {episode} | Score: {total_score:.2f} | Main Engine Fires: {main_fires}")
            break

env.close()

# Calculate and print the overall averages
avg_score = sum(scores) / len(scores)
avg_fires = sum(all_main_fires) / len(all_main_fires)

print("\n--- SUMMARY (5 LANDINGS) ---")
print(f"Average Score:             {avg_score:.2f}")
print(f"Average Main Engine Fires: {avg_fires:.1f}")
