import gymnasium as gym
import ale_py
gym.register_envs(ale_py)

env = gym.make("BreakoutNoFrameskip-v4")
print(f"Action meanings: {env.unwrapped.get_action_meanings()}")
