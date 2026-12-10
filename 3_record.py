import gymnasium as gym
from gymnasium.wrappers import RecordVideo
from stable_baselines3 import PPO

# rgb_array mode lets RecordVideo capture frames in the background
env = gym.make("LunarLander-v3", render_mode="rgb_array")

# Saves an .mp4 file into a new "videos" folder
env = RecordVideo(env, video_folder="./videos", name_prefix="baseline_landing")

# Load your trained AI brain
model = PPO.load("ppo_lunar_baseline")

obs, info = env.reset()
total_reward = 0

while True:
    action, _states = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
    total_reward += reward
    
    if terminated or truncated:
        break

print(f"Final Episode Score: {total_reward:.2f}")
env.close()
