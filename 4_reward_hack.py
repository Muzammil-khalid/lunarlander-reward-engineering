import gymnasium as gym
from gymnasium.wrappers import RecordVideo
from stable_baselines3 import PPO

class HoverHackWrapper(gym.Wrapper):
    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        
        vertical_speed = abs(obs[3])
        tilt = abs(obs[4])
        
        if tilt < 0.1 and vertical_speed < 0.1:
            reward += 1.0
            
        return obs, reward, terminated, truncated, info

env = gym.make("LunarLander-v3")
env = HoverHackWrapper(env)

print("Training the reward-hacked AI...")
model = PPO("MlpPolicy", env, verbose=1)
model.learn(total_timesteps=500_000)
model.save("ppo_lunar_hacked")
env.close()

print("Recording the hacked AI...")
eval_env = gym.make("LunarLander-v3", render_mode="rgb_array")
eval_env = RecordVideo(eval_env, video_folder="./videos", name_prefix="hacked_hovering")

obs, info = eval_env.reset()
raw_score = 0

while True:
    action, _states = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = eval_env.step(action)
    raw_score += reward
    
    if terminated or truncated:
        break

print(f"Hacked AI Raw Game Score: {raw_score:.2f}")
eval_env.close()
