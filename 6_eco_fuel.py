import gymnasium as gym
from gymnasium.wrappers import RecordVideo
from stable_baselines3 import PPO

class SuicideBurnWrapper(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self.landed_bonus_given = False

    def reset(self, **kwargs):
        self.landed_bonus_given = False
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        
        # 1. Heavy fuel tax to force free-falling instead of hovering
        if action == 2:            # Main engine
            reward -= 0.40
        elif action in (1, 3):   # Side thrusters
            reward -= 0.10
            
        # 2. Small time penalty so it doesn't drift
        reward -= 0.05

        # 3. Big payoff ONLY for a gentle two-leg touchdown
        vertical_speed = abs(obs[3])
        left_leg = obs[6]
        right_leg = obs[7]
        
        if left_leg == 1.0 and right_leg == 1.0 and not self.landed_bonus_given:
            if vertical_speed < 0.15:
                reward += 100.0
                self.landed_bonus_given = True

        return obs, reward, terminated, truncated, info

# 1. Train the Eco-Fuel AI
env = gym.make("LunarLander-v3")
env = SuicideBurnWrapper(env)

print("Training Eco-Fuel 'Suicide Burn' AI...")
model = PPO("MlpPolicy", env, verbose=1)
model.learn(total_timesteps=500_000)
model.save("ppo_lunar_ecofuel")
env.close()

# 2. Compare fuel usage & raw score against your Baseline model
def evaluate_fuel_and_score(trained_model, record=False):
    eval_env = gym.make("LunarLander-v3", render_mode="rgb_array" if record else None)
    if record:
        eval_env = RecordVideo(eval_env, video_folder="./videos", name_prefix="ecofuel_landing")
        
    obs, info = eval_env.reset()
    raw_score = 0
    main_engine_fires = 0
    side_engine_fires = 0
    
    while True:
        action, _ = trained_model.predict(obs, deterministic=True)
        if action == 2:
            main_engine_fires += 1
        elif action in (1, 3):
            side_engine_fires += 1
            
        obs, reward, terminated, truncated, info = eval_env.step(action)
        raw_score += reward
        if terminated or truncated:
            break
            
    eval_env.close()
    return raw_score, main_engine_fires, side_engine_fires

baseline_model = PPO.load("ppo_lunar_baseline")
base_score, base_main, base_side = evaluate_fuel_and_score(baseline_model, record=False)
eco_score, eco_main, eco_side = evaluate_fuel_and_score(model, record=True)

print("\n--- FUEL & SCORE COMPARISON ---")
print(f"Baseline AI -> Score: {base_score:.2f} | Main Engine Fires: {base_main} | Side Fires: {base_side}")
print(f"Eco-Fuel AI -> Score: {eco_score:.2f} | Main Engine Fires: {eco_main} | Side Fires: {eco_side}")
