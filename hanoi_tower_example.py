from matplotlib import pyplot as plt

from src.mdps.cmdp import HanoiContextSpace
from src.mdps.gcmdp import HanoiContextGoalSpace


if __name__ == "__main__":
    # Example 1: Tower of Hanoi CMDP
    print("=" * 60)
    print("Tower of Hanoi Context Space")
    print("=" * 60)
    
    hanoi_space = HanoiContextSpace(
        num_pins_range=[3, 4, 5],
        num_disks_range=[3, 4, 5, 6],
        distance='custom'
    )
    
    print(f"\nGenerated {len(hanoi_space.contexts)} contexts")
    print("\nExample contexts:")
    for ctx in hanoi_space.contexts:
        print(f"  {ctx}: {ctx.params}")
    
    print("\nGraph Statistics:")
    stats = hanoi_space.get_graph_statistics()
    for key, value in stats.items():
        print(f"  {key}: {value}")
    
    fig, _ = hanoi_space.visualize(
        title="Tower of Hanoi Context Graph",
        layout='circular',
        node_color_param='num_disks'
    )
    fig.show()
    input()

    # Example 2: Tower of Hanoi GCMDP
    print()
    print("=" * 60)
    print("Tower of Hanoi Context-Goal Space")
    print("=" * 60)
    
    hanoi_goal_space = HanoiContextGoalSpace(
        num_pins_range=[3, 4, 5],
        num_disks_range=[3, 4, 5, 6],
        distance='custom'
    )
    
    print(f"\nGenerated {len(hanoi_goal_space.pairs)} context-goal pairs")
    print("\nExample context-goal pairs:")
    for pair in hanoi_goal_space.pairs:
        print(f"  {pair}")
    
    print("\nGraph Statistics:")
    stats = hanoi_goal_space.get_graph_statistics()
    for key, value in stats.items():
        print(f"  {key}: {value}")
    
    fig, _ = hanoi_goal_space.visualize(
        title="Tower of Hanoi Context-Goal Graph",
        layout='circular',
        node_color_param='num_disks'
    )
    fig.show()
    input()
