"""
Hyperparameter Configuration and Experimental Constants

This module centralizes all hyperparameter specifications and algorithmic constants
required for Deep Q-Network training. The parameter values are selected based on
empirical findings from the DQN literature.
"""

import torch

# Computational device specification for tensor operations
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# Deep Q-Network algorithmic hyperparameters
TIMESTEPS = 6000000  # total environmental interaction steps for complete training
LR = 2.5e-4  # Adam optimizer learning rate coefficient
BATCH_SIZE = 64  # mini-batch size for stochastic gradient descent
C = 10000  # target network synchronization frequency (timesteps)
GAMMA = 0.99  # temporal discount factor for future reward estimation
TRAIN_FREQ = 4  # network update frequency following original DQN specification
DECAY_START = 0  # exploration annealing initiation timestep
FINAL_ANNEAL = 1000000  # exploration annealing completion timestep

# Experience replay buffer configuration parameters
BUFFER_PRELOAD = 50000  # initial random experience collection for buffer initialization
BUFFER_CAPACITY = 150000  # maximum experience storage capacity for circular buffer

# Model persistence and checkpointing configuration
SAVE_STEP = 850000  # minimum training steps before model checkpoint eligibility

# Reinforcement learning environment specification
GAME = 'PongNoFrameskip-v4'