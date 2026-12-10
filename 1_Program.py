import gymnasium as gym

env = gym.make("LunarLander-v3", render_mode="human")
obs, info = env.reset()

for step in range(500):
    action = env.action_space.sample()  # Pick a random engine action
    obs, reward, terminated, truncated, info = env.step(action)
    
    if step % 50 == 0:
        print(f"Step {step} | Height: {obs[1]:.2f} | Vertical Speed: {obs[3]:.2f}")

    if terminated or truncated:
        obs, info = env.reset()

env.close()
