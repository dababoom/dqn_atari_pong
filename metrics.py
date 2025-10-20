"""
Performance Metrics and Training Progress Monitoring

This module implements comprehensive tracking and analysis of training metrics
for Deep Q-Network learning, including episode reward accumulation, rolling
average computation, and performance trend analysis for training optimization.
"""

import numpy as np
from collections import deque


class MetricTracker:
    """
    Comprehensive Training Performance Monitoring System.
    
    This class maintains sliding window statistics for training metrics,
    enabling real-time performance assessment and trend analysis during
    Deep Q-Network training procedures.
    """
    
    def __init__(self, window_size=100):
        """
        Initialize performance tracking with specified window parameters.
        
        Args:
            window_size (int): Rolling window size for metric averaging computation
        """
        # configure sliding window for statistical computation
        self.window_size = window_size
        self.rewards = deque(maxlen=window_size)
        self.current_episode_reward = 0
     
    def add_step_reward(self, reward):
        """
        Accumulate step-wise reward for current episode tracking.
        
        Args:
            reward (float): Immediate reward signal from environment interaction
        """
        # aggregate reward for ongoing episode performance assessment
        self.current_episode_reward += reward
     
    def end_episode(self):
        """Process episode completion and update performance history."""
        # archive completed episode reward in sliding window
        self.rewards.append(self.current_episode_reward)
        # reinitialize episode accumulator for subsequent tracking
        self.current_episode_reward = 0
 
    @property
    def avg_reward(self):
        """
        Compute rolling average reward across sliding window.
        
        Returns:
            float: Mean episode reward over recent training history
        """
        return np.mean(self.rewards) if self.rewards else 0