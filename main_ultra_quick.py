#!/usr/bin/env python3
"""
Ultra-quick test runner for Mac Pro - completes in 1-2 minutes.
Perfect for testing the reorganized code structure.
"""

import time
import torch
from config_ultra_quick import *

def main_ultra_quick():
    """
    Execute ultra-rapid Deep Q-Network training for immediate algorithm validation.
    
    This function implements the most accelerated training protocol for rapid
    development iteration and system verification purposes.
    """
    print("Ultra-Quick DQN Test Mode")
    print("=" * 60)
    print(f"Device: {DEVICE}")
    print(f"Training steps: {TIMESTEPS:,}")
    print(f"Estimated time: 1-2 minutes on Mac Pro")
    print("=" * 60)
    
    start_time = time.time()
    
    # Import here to use the ultra-quick config
    from environment import make_env
    from replay_buffer import load_buffer
    from dqn_model import DQN
    from metrics import MetricTracker
    from training import train
    
    # Create models directory
    import os
    os.makedirs("models", exist_ok=True)
    
    # Load minimal buffer
    print("Loading minimal replay buffer...")
    buffer, env = load_buffer(BUFFER_PRELOAD, BUFFER_CAPACITY, GAME, device=DEVICE)
    buffer_time = time.time() - start_time
    print(f"   Buffer loaded in {buffer_time:.1f}s with {len(buffer)} experiences")
    
    # Create networks
    print("Creating neural networks...")
    q_net = DQN(env, decay_steps=FINAL_ANNEAL).to(DEVICE)
    target_net = DQN(env, decay_steps=FINAL_ANNEAL).to(DEVICE)
    target_net.load_state_dict(q_net.state_dict())
    
    optimizer = torch.optim.Adam(q_net.parameters(), lr=LR)
    metrics = MetricTracker(window_size=10)
    
    network_time = time.time() - start_time - buffer_time
    print(f"   Networks created in {network_time:.1f}s")
    
    # Train
    print("Starting ultra-quick training...")
    train(
        env=env,
        name="ultra_quick_test",
        q_network=q_net,
        target_network=target_net,
        optimizer=optimizer,
        timesteps=TIMESTEPS,
        replay=buffer,
        metrics=metrics,
        train_freq=TRAIN_FREQ,
        batch_size=BATCH_SIZE,
        gamma=GAMMA,
        decay_start=DECAY_START,
        C=C,
        device=DEVICE,
        save_step=SAVE_STEP
    )
    
    total_time = time.time() - start_time
    print(f"\nUltra-quick training completed!")
    print(f"Total time: {total_time/60:.1f} minutes")
    print(f"Final average reward: {metrics.avg_reward:.1f}")
    print(f"Network epsilon: {q_net.epsilon:.3f}")
    print("All components working correctly!")

if __name__ == "__main__":
    main_ultra_quick()