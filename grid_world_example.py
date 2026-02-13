from matplotlib import pyplot as plt

from src.mdps.cmdp import GridWorldContextSpace


if __name__ == "__main__":
    print("=" * 60)
    print("Grid World Context Space")
    print("=" * 60)
    
    gridworld_space = GridWorldContextSpace(
        grid_size_range=[x for x in range(4, 8)],
        obstacle_density_range=[0, 10, 20, 30],
        distance='euclidean'
    )
    
    print(f"\nGenerated {len(gridworld_space.contexts)} contexts")
    stats = gridworld_space.get_graph_statistics()
    print("\nGraph Statistics:")
    for key, value in stats.items():
        print(f"  {key}: {value}")
    
    fig = gridworld_space.visualize_3d(
        title="Grid World Context Graph",
        layout='circular',
        node_color_param='obstacle_density'
    )
    fig.show()

