#!/usr/bin/env python3
"""
Model Utility Functions for Deep Q-Network Model Management

This module provides shared functionality for model discovery, loading, and
management across different evaluation and testing components of the DQN system.
"""

import os
import glob


def find_latest_model(model_pattern="models/pong_dqn_best_*.pth"):
    """
    Locate the most recent trained model checkpoint for evaluation.
    
    This function searches for model files matching the specified pattern and
    returns the most recently modified checkpoint based on filesystem timestamps.
    
    Args:
        model_pattern (str): Glob pattern for model file discovery
        
    Returns:
        str: Filesystem path to the latest model checkpoint, or None if not found
    """
    model_files = glob.glob(model_pattern)
    if not model_files:
        print("No trained models found!")
        return None
    
    # Sort by modification time, get the most recent
    latest_model = max(model_files, key=os.path.getmtime)
    return latest_model


def extract_step_number(model_path):
    """
    Extract training step number from model filename.
    
    Args:
        model_path (str): Path to model checkpoint file
        
    Returns:
        int: Training step number, or 0 if extraction fails
    """
    try:
        step_num = int(model_path.split('_')[-1].replace('.pth', ''))
        return step_num
    except (ValueError, IndexError):
        return 0


def print_model_info(model_path):
    """
    Display formatted information about a model checkpoint.
    
    Args:
        model_path (str): Path to model checkpoint file
    """
    if model_path:
        step_num = extract_step_number(model_path)
        print(f"Testing latest model: {model_path}")
        print("=" * 60)
        print(f"Model trained for {step_num:,} steps")
        print("=" * 60)
    else:
        print("No models found to test!")