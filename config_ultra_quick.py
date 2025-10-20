"""Ultra-quick training configuration for very fast testing (1-2 minutes on Mac Pro)."""

import torch

# Device configuration - prioritize Mac's Metal Performance Shaders
DEVICE = 'mps' if torch.backends.mps.is_available() else 'cpu'

# Ultra-quick training hyperparameters
TIMESTEPS = 2000  # Very small - will finish in 1-2 minutes
LR = 2e-3  # Higher learning rate for faster convergence
BATCH_SIZE = 16  # Smaller batch for faster processing
C = 200  # Update target network very frequently
GAMMA = 0.95  # Slightly lower discount for faster learning
TRAIN_FREQ = 2  # Train more frequently
DECAY_START = 0  # Start decay immediately
FINAL_ANNEAL = 1000  # Very fast epsilon decay

# Minimal buffer configuration
BUFFER_PRELOAD = 500  # Very small buffer
BUFFER_CAPACITY = 2000  # Minimal capacity

# Model saving
SAVE_STEP = 500  # Save very frequently

# Environment configuration
GAME = 'PongNoFrameskip-v4'

print(f"Ultra-quick config loaded - using device: {DEVICE}")
print(f"Training will run for {TIMESTEPS:,} steps (~1-2 minutes)")
print(f"Buffer preload: {BUFFER_PRELOAD:,} experiences")