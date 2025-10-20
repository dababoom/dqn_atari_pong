"""
Reinforcement Learning Environment Configuration and Preprocessing Utilities

This module provides comprehensive environment setup and state preprocessing
functionality for Atari game environments. It implements standard preprocessing
pipelines including frame stacking, observation space transformations, and
compatibility wrappers for different gymnasium versions.
"""

import numpy as np
import gymnasium as gym
import ale_py
try:
    from gymnasium.wrappers import FrameStack
except ImportError:
    # In newer gymnasium versions, it's called FrameStackObservation
    from gymnasium.wrappers import FrameStackObservation as FrameStack
from stable_baselines3.common.atari_wrappers import (
    AtariWrapper,
    FireResetEnv,
)

# Initialize Arcade Learning Environment integration with gymnasium framework
gym.register_envs(ale_py)


class LazyFramesToNumpyWrapper(gym.ObservationWrapper):
    """
    Observation preprocessing wrapper for LazyFrames conversion.
    
    This wrapper ensures consistent data format by converting gymnasium's
    LazyFrames objects to standard numpy arrays for downstream processing.
    """
    
    def __init__(self, env):
        super().__init__(env)
        self.env = env

    def observation(self, observation):
        """
        Transform observation format for computational compatibility.
        
        Args:
            observation: Raw environment observation potentially in LazyFrames format
            
        Returns:
            numpy.ndarray: Standardized observation representation
        """
        # Execute LazyFrames format conversion when applicable
        try:
            # Attempt LazyFrames type identification for conversion
            from gymnasium.wrappers.frame_stack import LazyFrames
            if isinstance(observation, LazyFrames):
                return np.array(observation)
        except ImportError:
            # Implement fallback conversion strategies for compatibility
            if hasattr(observation, '__array__'):
                return np.array(observation)
            elif str(type(observation).__name__) == 'LazyFrames':
                return np.array(observation)
        
        return observation


def make_env(game, render='rgb_array'):
    """
    Instantiate and configure Atari environment with standardized preprocessing pipeline.
    
    This function implements the complete environment setup including Atari-specific
    wrappers, frame stacking for temporal representation, and compatibility handling
    for different gymnasium versions.
    
    Args:
        game (str): Atari environment identifier string
        render (str): Visualization mode specification for environment rendering
        
    Returns:
        gym.Env: Fully configured environment instance optimized for DQN training
    """
    env = gym.make(game, render_mode=render)
    env = AtariWrapper(env, terminal_on_life_loss=False, frame_skip=4)
    
    # Accommodate gymnasium version differences in FrameStack interface
    try:
        env = FrameStack(env, num_stack=4)
    except TypeError:
        # Apply alternative parameter specification for FrameStackObservation
        env = FrameStack(env, stack_size=4)
    
    env = LazyFramesToNumpyWrapper(env)
    
    # Apply game-specific initialization requirements for certain Atari environments
    if "FIRE" in env.unwrapped.get_action_meanings():
        env = FireResetEnv(env)
    
    return env