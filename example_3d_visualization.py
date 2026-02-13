"""
Example script demonstrating the new 3D visualization capability of ContextSpace.
"""

from src.mdps.utils.util_classes import ContextSpace

# Example 1: 3D parameter space (Hanoi Tower variation)
print("Creating a 3D context space...")
param_specs = {
    'num_pins': [3, 4, 5],
    'num_disks': [3, 4, 5],
    'difficulty': [1, 2, 3]
}

context_space = ContextSpace(
    param_specs=param_specs,
    distance_metric='euclidean'
)

print(f"Generated {len(context_space.contexts)} contexts")
print(f"Graph has {context_space.graph.number_of_edges()} edges")

# Create interactive 3D visualization using parameter coordinates
print("\nCreating 3D visualization using parameter coordinates...")
fig = context_space.visualize_3d(
    layout='params',  # Use the actual parameter values as x, y, z coordinates
    node_color_param='num_disks',  # Color nodes by number of disks
    title='Hanoi Tower Context Space (3D)',
    edge_threshold=5.0,  # Only show edges with distance <= 5
    show_edges=True,
    node_size=12
)

# Show the interactive plot (opens in browser)
fig.show()

# Alternative: Create 3D visualization using spring layout
print("\nCreating 3D visualization using spring layout...")
fig2 = context_space.visualize_3d(
    layout='spring',  # Use spring layout algorithm
    node_color_param='difficulty',  # Color nodes by difficulty
    title='Hanoi Tower Context Space (Spring Layout)',
    edge_threshold=3.0,
    show_edges=True,
    node_size=10
)

# Uncomment to show this visualization too
# fig2.show()

# Save the plot as HTML file
print("\nSaving interactive plot to HTML file...")
fig.write_html('context_space_3d.html')
print("Saved to: context_space_3d.html")

print("\nDone! You can now interact with the 3D graph:")
print("- Click and drag to rotate")
print("- Scroll to zoom")
print("- Hover over nodes to see details")
print("- Double-click to reset view")
