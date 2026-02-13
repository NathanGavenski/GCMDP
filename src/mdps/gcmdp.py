"""
Goal-Conditioned Context Graph Framework for GCMDPs
Extends the context framework to integrate goals as first-class entities
Aligned with the CRL paper's GCMDP formulation
"""

from typing import Dict, Tuple, Any, List
from matplotlib import pyplot as plt
import numpy as np

from src.mdps.utils.util_classes import Context, Goal, GoalType, ContextGoalSpace, ContextGoalPair


class HanoiContextGoalSpace(ContextGoalSpace):
    def __init__(
        self,
        num_pins_range: list[int],
        num_disks_range: list[int],
        distance: str = 'custom',
        **kwargs: Any
    ):

        context_goal_params = {
            'num_pins': num_pins_range,
            'num_disks': num_disks_range
        }
        
        def hanoi_distance(ctx1: Context, ctx2: Context) -> float:
            pin_diff = abs(ctx1.params['num_pins'] - ctx2.params['num_pins'])
            disk_diff = abs(ctx1.params['num_disks'] - ctx2.params['num_disks'])
            return pin_diff + disk_diff * 2
        
        goals = [
            Goal(
                GoalType.TERMINAL, ['all_on_peg_C'],
                name='all_on_peg_C',
                metadata={'description': 'All disks on peg C'}
            ),
            Goal(
                GoalType.TERMINAL, ['all_on_peg_B'],
                name='all_on_peg_B',
                metadata={'description': 'All disks on peg B'}
            ),
            Goal(
                GoalType.TERMINAL, ['all_on_peg_A'],
                name='all_on_peg_A',
                metadata={'description': 'All disks on peg A'}
            ),
        ]

        super().__init__(
            context_param_specs=context_goal_params,
            goals=goals,
            context_distance=distance,
            custom_context_distance=hanoi_distance,
            goal_distance='levenshtein',
            combine_distances='sum'
        )
        
    def get_graph_statistics(self) -> Dict[str, Any]:
        stats = super().get_graph_statistics()
        stats['num_pairs'] = len(self.pairs)
        return stats


class GridWorldContextGoalSpace(ContextGoalSpace):
    """Context-goal space for grid world problems"""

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
        context_goal_params = {
            'grid_size': grid_size_range,
            'obstacle_density': obstacle_density_range
        }
        
        # Define goals: different goal configurations
        goals = [
            # Simple goals
            Goal(
                GoalType.TERMINAL, ['goal_G'],
                name='goal_G',
                metadata={'description': 'Reach goal G'}
            )
        ]
        
        super().__init__(
            context_param_specs=context_goal_params,
            goals=goals,
            context_distance=distance,
            goal_distance='levenshtein',
            combine_distances='sum'
        )
