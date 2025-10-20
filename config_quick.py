"""
Accelerated Training Configuration for Rapid Algorithm Validation

This configuration module specifies reduced computational parameters optimized
for expedited training cycles on high-performance computing systems. The
hyperparameter adjustments maintain algorithmic integrity while enabling
rapid convergence assessment for development and debugging purposes.
"""

import torch

# Computational device optimization for Metal Performance Shaders
DEVICE = 'mps' if torch.backends.mps.is_available() else 'cpu'  # prioritize hardware acceleration

# Accelerated training hyperparameter specifications
TIMESTEPS = 10000  # reduced interaction steps for rapid convergence assessment
LR = 1e-3  # elevated learning rate for accelerated parameter optimization
BATCH_SIZE = 32  # reduced batch size for computational efficiency
C = 500  # increased target network synchronization frequency
GAMMA = 0.99  # maintained temporal discount factor
TRAIN_FREQ = 4  # preserved network update frequency
DECAY_START = 0  # immediate exploration annealing initiation
FINAL_ANNEAL = 5000  # accelerated exploration decay schedule

# Compressed buffer configuration parameters
BUFFER_PRELOAD = 1000  # reduced initial experience collection
BUFFER_CAPACITY = 5000  # minimized storage capacity for rapid initialization

# Frequent checkpointing for development monitoring
SAVE_STEP = 1000  # increased model persistence frequency for validation

# Environment configuration
GAME = 'PongNoFrameskip-v4'

print(f"Quick training config loaded - using device: {DEVICE}")
print(f"Training will run for {TIMESTEPS:,} steps (approximately 3-5 minutes)")
print(f"Buffer preload: {BUFFER_PRELOAD:,} experiences")