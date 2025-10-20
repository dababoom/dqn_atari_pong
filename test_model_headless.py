#!/usr/bin/env python3
"""
Headless Model Evaluation for Trained Deep Q-Network Policies

This module provides rapid performance assessment of trained DQN models without
visual rendering, enabling efficient batch evaluation and automated testing
procedures for policy validation.
"""

import os
import torch
import numpy as np
from environment import make_env
from dqn_model import DQN
from config_normal import GAME, DEVICE
from model_utils import find_latest_model

def evaluate_model_headless(model_path, num_episodes=3):
    """
    Execute headless policy evaluation for computational efficiency.
    
    Args:
        model_path (str): Filesystem path to trained model checkpoint
        num_episodes (int): Number of evaluation episodes for statistical assessment
        
    Returns:
        float: Average episode reward across evaluation trials
    """
    print(f"Testing model: {os.path.basename(model_path)}")
    
    # Create environment without human rendering
    env = make_env(GAME, render='rgb_array')  # No visual window
    
    # Load the trained model
    q_network = DQN(env)
    checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=False)
    q_network.load_state_dict(checkpoint['model_state_dict'])
    q_network.eval()
    q_network.epsilon = 0.01  # Almost no randomness for testing
    
    print(f"Model info:")
    print(f"   - Training step: {checkpoint.get('step', 'Unknown')}")
    print(f"   - Average reward: {checkpoint.get('avg_reward', 'Unknown')}")
    
    rewards = []
    
    for episode in range(num_episodes):
        obs, _ = env.reset()
        total_reward = 0
        steps = 0
        
        while steps < 10000:  # Max steps per episode to prevent infinite loops
            # Prepare observation
            batched_obs = np.expand_dims(obs.squeeze(), axis=0)
            obs_tensor = torch.as_tensor(batched_obs, dtype=torch.float32, device=DEVICE)
            
            # Get action from trained network
            with torch.no_grad():
                q_values = q_network(obs_tensor)
                action = torch.argmax(q_values).item()
            
            # Take action
            obs, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward
            steps += 1
            
            if terminated or truncated:
                break
        
        rewards.append(total_reward)
        print(f"Episode {episode + 1}: {total_reward} points ({steps} steps)")
    
    env.close()
    
    avg_reward = np.mean(rewards)
    print(f"\nResults:")
    print(f"   Average reward: {avg_reward:.1f}")
    print(f"   Best episode: {max(rewards)}")
    print(f"   Worst episode: {min(rewards)}")
    
    # Interpret results
    if avg_reward > 10:
        print("   Excellent! Your agent learned to play Pong very well!")
    elif avg_reward > 0:
        print("   Good! Your agent learned to score some points!")
    elif avg_reward > -10:
        print("   Decent! Your agent is learning but needs more training!")
    else:
        print("   Your agent needs more training time!")
    
    return avg_reward

def main_headless_test():
    """Execute headless evaluation on most recent model checkpoint."""
    # Locate most recent trained model using shared utility
    latest_model = find_latest_model()
    if not latest_model:
        return
    
    print("Quick Model Test (No Visual)")
    print("=" * 50)
    
    avg_reward = evaluate_model_headless(latest_model, num_episodes=5)
    
    print("=" * 50)
    print("Test completed!")

if __name__ == "__main__":
    main_headless_test()