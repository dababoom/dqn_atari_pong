#!/usr/bin/env python3
"""
Visual Model Evaluation for Trained Deep Q-Network Policies

This module provides comprehensive visual assessment of trained DQN models with
human-readable rendering, enabling qualitative policy analysis and performance
demonstration for trained reinforcement learning agents.
"""

import os
from training import test
from config_normal import GAME
from model_utils import find_latest_model, print_model_info


def main_visual_test():
    """
    Execute visual policy evaluation with human-readable rendering.
    
    This function locates the optimal trained model and demonstrates its
    performance through visual gameplay for qualitative assessment.
    """
    model_path = find_latest_model()
    
    if model_path:
        print_model_info(model_path)
        
        # Execute visual policy demonstration
        test(GAME, model_path, num_eps=5)
        
    else:
        print("No models found to test!")

if __name__ == "__main__":
    main_visual_test()