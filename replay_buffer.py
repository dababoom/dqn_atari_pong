"""
Experience Replay Buffer Implementation for Deep Q-Learning

This module provides a circular buffer data structure for storing and sampling
experience transitions in Deep Q-Network training. The implementation supports
efficient random sampling for decorrelated mini-batch generation and handles
tensor conversion for GPU acceleration.
"""

import numpy as np
import torch
try:
    from tqdm import tqdm
except ImportError:
    # Implement fallback progress indication for systems without tqdm
    def tqdm(iterable, desc=None):
        print(f"{desc}..." if desc else "Processing...")
        return iterable
from environment import make_env


class ReplayBuffer:
    """
    Circular Experience Replay Buffer for Temporal Difference Learning.
    
    This class implements a fixed-size circular buffer for storing experience
    transitions and providing efficient random sampling for mini-batch generation.
    The buffer maintains temporal diversity by overwriting oldest experiences
    when capacity is exceeded.
    """

    def __init__(self, capacity, device):
        """
        Initialize circular buffer with specified capacity and device configuration.
        
        Args:
            capacity (int): Maximum experience storage capacity for buffer
            device (str): Target computational device for tensor allocation
        """
        self.capacity = capacity
        self._buffer = np.zeros((capacity,), dtype=object)  # experience tuple storage array
        self._position = 0  # circular buffer write position tracker
        self._size = 0  # current buffer occupancy counter
        self.device = device

    def store(self, experience):
        """
        Insert experience transition into circular buffer with overflow handling.
        
        Args:
            experience (tuple): SARS transition tuple (state, action, reward, next_state, done)
        """
        idx = self._position % self.capacity  # compute circular buffer insertion index
        self._buffer[idx] = experience
        self._position += 1
        self._size = min(self._size + 1, self.capacity)  # maintain accurate size tracking

    def sample(self, batch_size):
        """
        Generate random mini-batch of experiences for neural network training.
        
        Args:
            batch_size (int): Number of experience transitions to sample
            
        Returns:
            tuple: Batched tensors (states, actions, rewards, next_states, dones)
        """
        # extract valid experience range from circular buffer
        buffer = self._buffer[0:min(self._position-1, self.capacity-1)]
        # perform uniform random sampling with replacement
        batch = np.random.choice(buffer, size=[batch_size], replace=True)

        # convert experience components to device-allocated tensors
        return (
            self.transform(batch, 0, shape=(batch_size, 4, 84, 84), dtype=torch.float32),
            self.transform(batch, 1, shape=(batch_size, 1), dtype=torch.int64),
            self.transform(batch, 2, shape=(batch_size, 1), dtype=torch.float32),
            self.transform(batch, 3, shape=(batch_size, 4, 84, 84), dtype=torch.float32),
            self.transform(batch, 4, shape=(batch_size, 1), dtype=torch.bool)
        )
     
    def transform(self, batch, index, shape, dtype):
        """
        Convert experience batch component to properly formatted tensor.
        
        Args:
            batch (np.array): Sampled experience transition batch
            index (int): Tuple component index for extraction
            shape (tuple): Target tensor dimensionality specification
            dtype (torch.dtype): Required tensor data type
            
        Returns:
            torch.Tensor: Device-allocated tensor with specified format
        """
        # extract and reshape batch component according to requirements
        batched_values = np.array([val[index] for val in batch]).reshape(shape)
        # allocate tensor on specified computational device
        batched_values = torch.as_tensor(batched_values, dtype=dtype, device=self.device)
        return batched_values

    # Container protocol implementation for debugging and inspection
    def __len__(self):
        return self._size

    def __getitem__(self, index):
        return self._buffer[index]

    def __setitem__(self, index, value: tuple):
        self._buffer[index] = value


def load_buffer(preload, capacity, game, *, device):
    """
    Initialize replay buffer with random exploration experiences.
    
    This function pre-populates the experience replay buffer with transitions
    generated through random policy exploration, ensuring sufficient data
    diversity before training commences.
    
    Args:
        preload (int): Number of random experiences for buffer initialization
        capacity (int): Maximum buffer storage capacity
        game (str): Atari environment identifier
        device (str): Target computational device specification
        
    Returns:
        tuple: (ReplayBuffer, environment) - initialized buffer and environment instance
    """
    # instantiate reinforcement learning environment
    env = make_env(game)
    # initialize circular experience buffer
    buffer = ReplayBuffer(capacity, device=device)
 
    # initialize environment state for experience collection
    observation, _ = env.reset()
    # execute random exploration for buffer initialization
    for _ in tqdm(range(preload), desc="Loading replay buffer"):
        # sample uniformly random action from action space
        action = env.action_space.sample()
   
        observation_prime, reward, terminated, truncated, _ = env.step(action)
     
        # store complete SARS transition in experience buffer
        buffer.store((
            observation.squeeze(),  # remove extraneous channel dimensions
            action,
            reward,
            observation_prime.squeeze(),
            terminated or truncated))
        # advance state for subsequent transition
        observation = observation_prime
     
        # handle episode termination and environment reset
        done = terminated or truncated
        if done:
            observation, _ = env.reset()
 
    # return initialized buffer and environment for training
    return buffer, env