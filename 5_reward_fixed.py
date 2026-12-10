import gymnasium as gym
from gymnasium.wrappers import RecordVideo
from stable_baselines3 import PPO

class FixedRewardWrapper(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self.prev_height = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.prev_height = obs[1]
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        current_height = obs[1]
        tilt = abs(obs[4])
        
        reward -= 0.05
        
        height_change = self.prev_height - current_height
        if tilt < 0.2:
            reward += height_change * 10.0
            
        self.prev_height = current_height
        return obs, reward, terminated, truncated, info

# 1. Train the fixed AI
env = gym.make("LunarLander-v3")
env = FixedRewardWrapper(env)

print("Training the fixed AI...")
model = PPO("MlpPolicy", env, verbose=1)
model.learn(total_timesteps=500_000)
model.save("ppo_lunar_fixed")
env.close()

print("Testing fixed AI without wrapper...")
eval_env = gym.make("LunarLander-v3", render_mode="rgb_array")
eval_env = RecordVideo(eval_env, video_folder="./videos", name_prefix="fixed_landing")

scores = []
for episode in range(10):
    obs, info = eval_env.reset()
    ep_score = 0
    while True:
        action, _states = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = eval_env.step(action)
        ep_score += reward
        if terminated or truncated:
            break
    scores.append(ep_score)
    print(f"Attempt {episode + 1}: {ep_score:.2f}")

print(f"\nAverage Raw Score across 10 attempts: {sum(scores)/len(scores):.2f}")
eval_env.close()
