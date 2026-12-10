import gymnasium as gym
from stable_baselines3 import PPO

env = gym.make("LunarLander-v3")

model = PPO("MlpPolicy", env, verbose=1)

print("Training started... Watch 'ep_rew_mean' climb!")
model.learn(total_timesteps=500_000)

model.save("ppo_lunar_baseline")
env.close()
print("Done! Model saved as ppo_lunar_baseline.zip")