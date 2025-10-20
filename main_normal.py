"""
Deep Q-Network (DQN) Implementation for Reinforcement Learning in Atari Environments

This module implements a comprehensive Deep Q-Network algorithm for training 
autonomous agents in the Atari Pong environment. The implementation follows 
the seminal work of Mnih et al. (2015).
"""

import torch
import os
from config_normal import *
from environment import make_env
from replay_buffer import load_buffer
from dqn_model import DQN
from metrics import MetricTracker
from training import train, test

print("You are using:", DEVICE)

# Initialize model persistence directory structure
os.makedirs("models", exist_ok=True)

def main():
    """
    Primary training orchestration function for Deep Q-Network learning.
    
    This function coordinates the complete training pipeline, including experience
    replay buffer initialization, neural network instantiation, and the execution
    of the DQN learning algorithm with specified hyperparameters.
    """
    # Initialize experience replay buffer with stochastic exploration data
    print("Loading replay buffer...")
    buffer_pong, env_pong = load_buffer(
        BUFFER_PRELOAD, 
        BUFFER_CAPACITY, 
        game=GAME, 
        device=DEVICE
    )

    # Instantiate main and target neural network architectures
    print("Creating DQN networks...")
    q_network_pong = DQN(env_pong, decay_steps=FINAL_ANNEAL).to(DEVICE)
    target_network_pong = DQN(env_pong, decay_steps=FINAL_ANNEAL).to(DEVICE)
    target_network_pong.load_state_dict(q_network_pong.state_dict())

    # Configure adaptive moment estimation optimizer
    optimizer_pong = torch.optim.Adam(q_network_pong.parameters(), lr=LR)

    # Initialize performance monitoring and evaluation metrics
    metrics = MetricTracker()

    print("Starting training...")
    # Execute Deep Q-Network training algorithm
    train(
        env=env_pong,
        name="pong",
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

    print("\nTraining completed!")


def test_trained_model(model_path):
    """
    Evaluate the performance of a trained Deep Q-Network model.
    
    Args:
        model_path (str): Filesystem path to the serialized model checkpoint
    """
    if os.path.exists(model_path):
        print(f"Testing model: {model_path}")
        test(GAME, model_path, num_eps=5)
    else:
        print(f"Model file not found: {model_path}")


if __name__ == "__main__":
    # Execute training phase of the reinforcement learning algorithm
    main()
    
    # Conduct performance evaluation on optimal learned policy
    test_trained_model('models/pong_dqn_best_6000000.pth')