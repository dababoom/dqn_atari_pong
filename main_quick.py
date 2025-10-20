"""
Accelerated Deep Q-Network Training Protocol for Rapid Algorithm Validation

This module implements a compressed training configuration designed for expedited
algorithm verification and development iteration. The reduced hyperparameter
specifications enable rapid convergence assessment while maintaining algorithmic
integrity for preliminary performance evaluation.
"""

import torch
import os
import time
from config_quick import *  # Use quick config instead of regular config
from environment import make_env
from replay_buffer import load_buffer
from dqn_model import DQN
from metrics import MetricTracker
from training import train, test

print("Quick DQN Training Mode")
print("=" * 50)

# Establish model persistence directory infrastructure
os.makedirs("models", exist_ok=True)

def main_quick():
    """
    Execute accelerated training protocol for rapid algorithm validation.
    
    This function implements a streamlined training procedure with reduced
    computational requirements for development and debugging purposes.
    """
    start_time = time.time()
    
    # Initialize compact experience replay buffer
    print("Loading small replay buffer...")
    buffer_pong, env_pong = load_buffer(
        BUFFER_PRELOAD, 
        BUFFER_CAPACITY, 
        game=GAME, 
        device=DEVICE
    )

    # Instantiate neural network architectures
    print("Creating DQN networks...")
    q_network_pong = DQN(env_pong, decay_steps=FINAL_ANNEAL).to(DEVICE)
    target_network_pong = DQN(env_pong, decay_steps=FINAL_ANNEAL).to(DEVICE)
    target_network_pong.load_state_dict(q_network_pong.state_dict())

    # Configure gradient optimization algorithm
    optimizer_pong = torch.optim.Adam(q_network_pong.parameters(), lr=LR)

    # Initialize performance monitoring with reduced window
    metrics = MetricTracker(window_size=20)  # optimized for rapid feedback assessment

    print(f"Starting quick training for {TIMESTEPS:,} steps...")
    print("This should complete in 3-5 minutes on Mac M3 Pro")
    print("-" * 50)
    
    # Start training
    train(
        env=env_pong,
        name="pong_quick",
        q_network=q_network_pong,
        target_network=target_network_pong,
        optimizer=optimizer_pong,
        timesteps=TIMESTEPS,
        replay=buffer_pong,
        metrics=metrics,
        train_freq=TRAIN_FREQ,
        batch_size=BATCH_SIZE,
        gamma=GAMMA,
        decay_start=DECAY_START,
        C=C,
        device=DEVICE,
        save_step=SAVE_STEP
    )

    end_time = time.time()
    training_time = (end_time - start_time) / 60  # Convert to minutes
    
    print(f"\nQuick training completed in {training_time:.1f} minutes!")
    print(f"Final average reward: {metrics.avg_reward:.1f}")


def test_quick_model():
    """Test the quick trained model."""
    model_path = f'models/pong_quick_dqn_best_{TIMESTEPS}.pth'
    if os.path.exists(model_path):
        print(f"\nTesting quick model: {model_path}")
        test(GAME, model_path, num_eps=2)
    else:
        print(f"\nNo model found at {model_path}")
        # Try to find any saved model
        models = [f for f in os.listdir('models') if f.startswith('pong_quick')]
        if models:
            latest_model = f'models/{sorted(models)[-1]}'
            print(f"Testing latest available model: {latest_model}")
            test(GAME, latest_model, num_eps=2)


if __name__ == "__main__":
    # Run quick training
    main_quick()
    
    # Test the trained model
    test_quick_model()
    
    print("\n" + "=" * 50)
    print("Quick training and testing completed!")
    print("For full training, run: pipenv run python main_normal.py")