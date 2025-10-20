"""
Deep Q-Network Architecture Implementation for Value Function Approximation

This module defines the neural network architecture employed in Deep Q-Learning,
implementing convolutional layers optimized for processing high-dimensional
visual state representations from Atari game environments. The network design
follows the architectural specifications outlined in the foundational DQN literature.
"""

import numpy as np
import torch
import torch.nn as nn


class DQN(nn.Module):
    """
    Convolutional Deep Q-Network for Value Function Approximation.
    
    This class implements a deep neural network architecture specifically designed
    for learning optimal action-value functions in high-dimensional state spaces.
    The network employs convolutional layers for feature extraction from visual
    inputs, followed by fully connected layers for action-value estimation.
    """

    def __init__(
        self,
        env,
        in_channels=4,  # dimensionality of stacked temporal frames
        hidden_filters=[16, 32],  # convolutional feature map dimensions
        start_epsilon=0.99,  # initial exploration probability parameter
        max_decay=0.1,  # terminal exploration probability value
        decay_steps=1000,  # annealing schedule duration for exploration
        *args,
        **kwargs
    ) -> None:
        """
        Initialize the Deep Q-Network architecture and exploration parameters.
        
        Args:
            env: Reinforcement learning environment providing action space specifications
            in_channels (int): Input channel dimensionality for temporal frame stacking
            hidden_filters (list): Convolutional layer filter configurations
            start_epsilon (float): Initial exploration probability for epsilon-greedy policy
            max_decay (float): Asymptotic exploration probability value
            decay_steps (int): Training steps required for complete exploration annealing
        """
        super().__init__(*args, **kwargs)
     
        # Initialize exploration and network configuration parameters
        self.start_epsilon = start_epsilon
        self.epsilon = start_epsilon
        self.max_decay = max_decay
        self.decay_steps = decay_steps
        self.env = env
        self.num_actions = env.action_space.n
   
        # Construct sequential neural network architecture for efficient forward propagation
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, hidden_filters[0], kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(hidden_filters[0], hidden_filters[1], kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Flatten(start_dim=1),
            nn.Linear(hidden_filters[1] * 9 * 9, 512),  # spatial dimension computed via convolutional arithmetic
            nn.ReLU(),
            nn.Linear(512, self.num_actions)
        )
       
        # Apply He initialization for optimal gradient flow in ReLU networks
        self.apply(self._init)

    def forward(self, x):
        """
        Execute forward propagation through the neural network.
        
        Args:
            x (torch.Tensor): High-dimensional state representation tensor
            
        Returns:
            torch.Tensor: Action-value function estimates for all discrete actions
        """
        # Apply pixel intensity normalization to unit interval [0.0, 1.0]
        return self.layers(x / 255.0)

    def epsilon_greedy(self, state, dim=1):
        """
        Implement epsilon-greedy exploration strategy for action selection.
        
        Args:
            state (torch.Tensor): Current environmental state representation
            dim (int): Tensor dimension for argmax operation
            
        Returns:
            torch.Tensor: Selected action according to exploration-exploitation balance
        """
        rng = np.random.random()  # Generate uniform random variable for stochastic decision
     
        if rng < self.epsilon:  # Execute exploration with probability epsilon
            # Sample uniformly from action space for exploration
            action = self.env.action_space.sample()
            action = torch.tensor(action)
        else:
            # Disable gradient computation for inference-only forward pass
            with torch.no_grad():
                q_values = self(state)
            # Select greedy action based on maximum estimated value
            action = torch.argmax(q_values, dim=dim)

        return action
 
    def epsilon_decay(self, step):
        """
        Apply linear annealing schedule to exploration probability parameter.
        
        Args:
            step (int): Current training iteration for annealing computation
        """
        self.epsilon = self.max_decay + (self.start_epsilon - self.max_decay) * max(0, (self.decay_steps - step) / self.decay_steps)
 
    def _init(self, m):
        """
        Apply He initialization scheme for network weight parameters.
        
        Args:
            m: Neural network module requiring weight initialization
        """
        if isinstance(m, (nn.Linear, nn.Conv2d)):
            nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
            if m.bias is not None:
                nn.init.zeros_(m.bias)