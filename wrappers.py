import gymnasium as gym
import numpy as np
from gymnasium.wrappers import AtariPreprocessing, FrameStackObservation, TransformObservation

class FireResetEnv(gym.Wrapper):
    def __init__(self, env: gym.Env):
        super().__init__(env)
        assert env.unwrapped.get_action_meanings()[1] == 'FIRE'
        assert len(env.unwrapped.get_action_meanings()) >= 3

    def reset(self, **kwargs):
        self.env.reset(**kwargs)
        obs, _, terminated, truncated, info = self.env.step(1)
        if terminated or truncated:
            obs, info = self.env.reset(**kwargs)
        return obs, info

class EpisodicLifeEnv(gym.Wrapper):
    """
    Make end-of-life == end-of-episode, but only reset on true game over.
    Done by DeepMind for the DQN and co. since it helps value estimation.
    """
    def __init__(self, env):
        super().__init__(env)
        self.lives = 0
        self.was_real_done = True

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.was_real_done = terminated or truncated
        # check current lives, make loss of life terminal,
        # then update lives to handle bonus lives
        lives = self.env.unwrapped.ale.lives()
        if 0 < lives < self.lives:
            # for Qbert sometimes we stay in lives == 0 condition for a few frames
            # so it's important to keep lives > 0, so that we only reset once
            # the environment advertises the episode is actually done
            terminated = True
        self.lives = lives
        return obs, reward, terminated, truncated, info

    def reset(self, **kwargs):
        """
        Reset only when lives are exhausted.
        This way all states are still reachable even though lives are episodic,
        and the learner need not know about any of this behind-the-scenes.
        """
        if self.was_real_done:
            obs, info = self.env.reset(**kwargs)
        else:
            # no-op step to advance from terminal/lost life state
            obs, _, terminated, truncated, info = self.env.step(0)
            if terminated or truncated:
                 obs, info = self.env.reset(**kwargs)
        self.lives = self.env.unwrapped.ale.lives()
        return obs, info

class RestrictActionWrapper(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self.action_space = gym.spaces.Discrete(2)
        # Mapping: 0 -> 2 (RIGHT), 1 -> 3 (LEFT)
        self.action_map = {0: 2, 1: 3}

    def step(self, action):
        return self.env.step(self.action_map[action])

def make_atari_env(env_id, render_mode=None, restrict_actions=False, **kwargs):
    """
    Apply standard Atari wrappers:
    1. NoopReset
    2. MaxAndSkip (handled by AtariPreprocessing)
    3. EpisodicLife
    4. FireReset
    5. WarpFrame (Grayscale + Resize) (handled by AtariPreprocessing)
    6. ClipReward (handled by agent usually, but can be here)
    7. FrameStack
    """
    env = gym.make(env_id, render_mode=render_mode)
    
    # Standard Atari Preprocessing
    # grayscale_obs=True -> returns (84, 84)
    # scale_obs=True -> returns float [0,1] (we usually do this in agent, but can do here)
    # For compatibility with existing agent code which expects 0-255 uint8, we keep scale_obs=False
    env = AtariPreprocessing(env, noop_max=30, frame_skip=4, screen_size=84, terminal_on_life_loss=False, grayscale_obs=True, scale_obs=False)
    
    # Add Episodic Life (treat life loss as terminal for training)
    env = EpisodicLifeEnv(env)
    
    # Fire Reset (press fire to start)
    if 'FIRE' in env.unwrapped.get_action_meanings():
        env = FireResetEnv(env)
    
    # Restrict actions if requested
    if restrict_actions:
        env = RestrictActionWrapper(env)
        
    # Stack 4 frames
    # This changes obs shape from (84, 84) to (4, 84, 84)
    env = FrameStackObservation(env, stack_size=4)
    
    return env
