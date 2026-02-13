"""
Context Graph Framework for Contextual MDPs
Defines contexts as nodes in a graph with configurable distance metrics
"""

import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from itertools import product
from typing import Dict, List, Tuple, Callable, Optional, Any
from dataclasses import dataclass, field
from src.mdps.utils.util_classes import Context, ContextSpace


class HanoiContextSpace(ContextSpace):
    """Context space specifically for Tower of Hanoi problems"""

    def __init__(
        self,
        num_pins_range: List[int],
        num_disks_range: List[int],
        distance: str = 'custom'
    ):
        """
        Args:
            num_pins_range: List of possible number of pins (e.g., [3, 4, 5])
            num_disks_range: List of possible number of disks (e.g., [3, 4, 5, 6])
        """
        param_specs = {
            'num_pins': num_pins_range,
            'num_disks': num_disks_range
        }
        
        def hanoi_distance(ctx1: Context, ctx2: Context) -> float:
            pin_diff = abs(ctx1.params['num_pins'] - ctx2.params['num_pins'])
            disk_diff = abs(ctx1.params['num_disks'] - ctx2.params['num_disks'])
            return pin_diff + disk_diff * 2
        
        super().__init__(
            param_specs,
            distance_metric=distance, 
            custom_distance=hanoi_distance
        )
    
    def get_optimal_moves(self, context: Context) -> int:
        """Get theoretical minimum number of moves for a Hanoi configuration"""
        n = context.params['num_disks']
        k = context.params['num_pins']
        
        if k == 3:
            return 2**n - 1
        else:
            # Approximation for k > 3 (Frame-Stewart algorithm)
            # This is simplified; exact formula is more complex
            return 2**n - 1  # Placeholder


class GridWorldContextSpace(ContextSpace):
    """Context space for grid world problems with varying sizes and obstacles"""

    def __init__(
        self,
        grid_size_range: List[int],
        obstacle_density_range: List[int],
        distance: str = 'euclidean'
    ):
        """
        Args:
            grid_size_range: List of possible grid sizes (e.g., [5, 8, 10, 15])
            obstacle_density_range: List of obstacle densities (0-100)
        """
        param_specs = {
            'grid_size': grid_size_range,
            'obstacle_density': obstacle_density_range
        }
        
        super().__init__(
            param_specs,
            distance_metric=distance
        )
