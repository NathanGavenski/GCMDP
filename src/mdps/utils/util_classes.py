"""
Shared utility classes for CMDP and GCMDP frameworks.
"""
from dataclasses import dataclass
from enum import Enum    
from functools import partial
from itertools import product
from typing import Dict, List, Tuple, Callable, Optional, Any

import numpy as np
import networkx as nx
import matplotlib.pyplot as plt

from src.mdps.utils.plot_utils import hover


@dataclass
class Context:
    """Represents a single context in a contextual MDP"""
    params: Dict[str, Any]
    name: Optional[str] = None
    
    def __post_init__(self):
        if self.name is None:
            # Auto-generate name from parameters
            param_str = "_".join(f"{k}{v}" for k, v in sorted(self.params.items()))
            self.name = param_str
    
    def __hash__(self):
        return hash(self.name)
    
    def __eq__(self, other):
        if other is None or not isinstance(other, Context):
            return False
        return self.name == other.name
    
    def __repr__(self):
        return f"Context({self.name})"


class ContextSpace:
    """
    Defines a space of contexts based on parameter specifications.
    Computes distances between contexts and creates a graph structure.
    """
    
    def __init__(
        self, 
        param_specs: Dict[str, List], 
        distance_metric: str = 'manhattan',
        custom_distance: Optional[Callable] = None
    ) -> None:
        """
        Args:
            param_specs: Dictionary mapping parameter names to lists of possible values
                        e.g., {'num_pins': [3, 4, 5], 'num_disks': [3, 4, 5, 6]}
            distance_metric: 'manhattan', 'euclidean', 'hamming', or 'custom'
            custom_distance: Custom distance function if metric is 'custom'
        """
        self.param_specs = param_specs
        self.distance_metric = distance_metric
        self.custom_distance = custom_distance
        
        # Generate all contexts
        self.contexts = self._generate_contexts()
        
        # Build graph
        self.graph = self._build_graph()
    
    def _generate_contexts(self) -> List[Context]:
        """Generate all possible contexts from parameter specifications"""
        param_names = list(self.param_specs.keys())
        param_values = [self.param_specs[name] for name in param_names]
        
        contexts = []
        for values in product(*param_values):
            params = dict(zip(param_names, values))
            contexts.append(Context(params))
        
        return contexts
    
    def _compute_distance(self, ctx1: Context, ctx2: Context) -> float:
        """Compute distance between two contexts"""
        if self.distance_metric == 'custom' and self.custom_distance:
            return self.custom_distance(ctx1, ctx2)
        
        # Extract numeric parameters
        params1 = np.array([v for v in ctx1.params.values() if isinstance(v, (int, float))])
        params2 = np.array([v for v in ctx2.params.values() if isinstance(v, (int, float))])
        
        if self.distance_metric == 'manhattan':
            return np.sum(np.abs(params1 - params2))
        elif self.distance_metric == 'euclidean':
            return np.sqrt(np.sum((params1 - params2) ** 2))
        elif self.distance_metric == 'hamming':
            return np.sum(params1 != params2)
        else:
            raise ValueError(f"Unknown distance metric: {self.distance_metric}")
    
    def _build_graph(self, threshold: Optional[float] = None) -> nx.Graph:
        """
        Build a graph where nodes are contexts and edges connect similar contexts
        
        Args:
            threshold: Only connect contexts with distance <= threshold
                      If None, all pairs are connected (complete graph)
        """
        G = nx.Graph()
        
        # Add nodes
        for ctx in self.contexts:
            G.add_node(ctx, **ctx.params)
        
        # Add edges with distances
        for i, ctx1 in enumerate(self.contexts):
            for ctx2 in self.contexts[i+1:]:
                dist = self._compute_distance(ctx1, ctx2)
                if threshold is None or dist <= threshold:
                    G.add_edge(ctx1, ctx2, weight=dist)
        
        return G
    
    def get_neighbors(self, context: Context, max_distance: float = 1.0) -> List[Tuple[Context, float]]:
        """Get neighboring contexts within max_distance"""
        neighbors = []
        for ctx in self.contexts:
            if ctx != context:
                dist = self._compute_distance(context, ctx)
                if dist <= max_distance:
                    neighbors.append((ctx, dist))
        return sorted(neighbors, key=lambda x: x[1])
    
    def visualize(self, 
        layout: str = 'spring',
        figsize: Tuple[int, int] = (14, 10),
        show_edge_labels: bool = True,
        node_color_param: Optional[str] = None,
        title: Optional[str] = None,
        edge_threshold: Optional[float] = None
    ) -> Tuple[plt.Figure, plt.Axes]:
        """
        Visualize the context graph
        
        Args:
            layout: 'spring', 'circular', 'kamada_kawai', 'spectral', or 'grid'
            figsize: Figure size
            show_edge_labels: Whether to show distance values on edges
            node_color_param: Parameter name to use for node coloring
            title: Plot title
            edge_threshold: Only show edges with weight <= threshold
        """
        # Filter edges by threshold if specified
        G = self.graph.copy()
        if edge_threshold is not None:
            edges_to_remove = [(u, v) for u, v, d in G.edges(data=True) if d['weight'] > edge_threshold]
            G.remove_edges_from(edges_to_remove)
        
        fig, ax = plt.subplots(figsize=figsize)
        
        # Choose layout
        if layout == 'spring':
            pos = nx.spring_layout(G, k=2, iterations=50, seed=42)
        elif layout == 'circular':
            pos = nx.circular_layout(G)
        elif layout == 'kamada_kawai':
            pos = nx.kamada_kawai_layout(G)
        elif layout == 'spectral':
            pos = nx.spectral_layout(G)
        elif layout == 'grid':
            # Custom grid layout for 2D parameter spaces
            if len(self.param_specs) == 2:
                param_names = list(self.param_specs.keys())
                pos = {}
                for node in G.nodes():
                    x = node.params[param_names[0]]
                    y = node.params[param_names[1]]
                    pos[node] = (x, y)
            else:
                pos = nx.spring_layout(G)
        else:
            pos = nx.spring_layout(G)
        
        # Node colors based on parameter
        if node_color_param and node_color_param in self.param_specs:
            node_colors = [node.params[node_color_param] for node in G.nodes()]
            cmap = plt.cm.viridis
        else:
            node_colors = 'lightblue'
            cmap = None
        
        # Draw nodes
        nodes = nx.draw_networkx_nodes(
            G, pos,
            node_color=node_colors,
            node_size=800,
            cmap=cmap,
            alpha=0.9,
            ax=ax
        )
        
        # Draw edges with varying thickness based on inverse distance
        edges = G.edges()
        weights = [G[u][v]['weight'] for u, v in edges]
        if weights:
            max_weight = max(weights)
            # Inverse: closer contexts get thicker edges
            edge_widths = [3 * (1 - w/max_weight) + 0.5 for w in weights]
            
            edge_collection = nx.draw_networkx_edges(
                G, pos,
                width=edge_widths,
                alpha=0.5,
                ax=ax
            )
        else:
            edge_collection = None
        
        # Draw labels
        labels = {node: node.name for node in G.nodes()}
        nx.draw_networkx_labels(G, pos, labels, font_size=8, ax=ax)
        
        # Draw edge labels (distances)
        if show_edge_labels and G.edges():
            edge_labels = {(u, v): f"{d['weight']:.1f}" for u, v, d in G.edges(data=True)}
            nx.draw_networkx_edge_labels(G, pos, edge_labels, font_size=6, ax=ax)
        
        # Add colorbar if using parameter coloring
        # if node_color_param and cmap:
        #     sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=min(node_colors), vmax=max(node_colors)))
        #     sm.set_array([])
        #     cbar = plt.colorbar(sm, ax=ax)
        #     cbar.set_label(node_color_param, rotation=270, labelpad=20)
        
        if title:
            ax.set_title(title, fontsize=14, fontweight='bold')
        else:
            ax.set_title(f"Context Graph ({len(G.nodes())} contexts)", fontsize=14, fontweight='bold')
        
        ax.axis('off')

        # Add hover functionality
        annot = ax.annotate(
            "", 
            xy=(0,0), 
            xytext=(20,20),textcoords="offset points",
            bbox=dict(boxstyle="round", fc="w"),
            arrowprops=dict(arrowstyle="->")
        )
        annot.set_visible(False)
        hover_func = partial(
            hover, 
            annot=annot, 
            fig=fig, 
            ax=ax, 
            nodes=nodes, 
            edge_collection=edge_collection, 
            G=G, 
            pos=pos
        )
        fig.canvas.mpl_connect("motion_notify_event", hover_func)

        plt.tight_layout()
        return fig, ax
    
    def visualize_3d(
        self,
        layout: str = 'spring',
        node_color_param: Optional[str] = None,
        title: Optional[str] = None,
        edge_threshold: Optional[float] = None,
        show_edges: bool = True,
        node_size: int = 10
    ):
        """
        Visualize the context graph in interactive 3D using plotly.
        
        Args:
            layout: '3d_spring' or 'params' (use first 3 parameters as x,y,z coordinates)
            node_color_param: Parameter name to use for node coloring
            title: Plot title
            edge_threshold: Only show edges with weight <= threshold
            show_edges: Whether to show edges
            node_size: Size of the nodes in the plot
            
        Returns:
            plotly.graph_objects.Figure: Interactive 3D figure
        """
        try:
            import plotly.graph_objects as go
        except ImportError:
            raise ImportError("plotly is required for 3D visualization. Install with: pip install plotly")
        
        # Filter edges by threshold if specified
        G = self.graph.copy()
        if edge_threshold is not None:
            edges_to_remove = [(u, v) for u, v, d in G.edges(data=True) if d['weight'] > edge_threshold]
            G.remove_edges_from(edges_to_remove)
        
        # Determine node positions in 3D
        if layout == 'params' and len(self.param_specs) >= 3:
            # Use first three parameters as x, y, z coordinates
            param_names = list(self.param_specs.keys())[:3]
            pos_3d = {}
            for node in G.nodes():
                x = node.params[param_names[0]]
                y = node.params[param_names[1]]
                z = node.params[param_names[2]]
                pos_3d[node] = (x, y, z)
        else:
            # Use spring layout in 3D
            pos_2d = nx.spring_layout(G, dim=2, k=2, iterations=50, seed=42)
            # Add a third dimension based on node degree or parameter
            pos_3d = {}
            for node in G.nodes():
                x, y = pos_2d[node]
                # Use node degree or a parameter for z-axis
                if node_color_param and node_color_param in node.params:
                    z = float(node.params[node_color_param]) / max(
                        n.params[node_color_param] for n in G.nodes()
                    )
                else:
                    z = G.degree(node) / max(dict(G.degree()).values()) if G.degree() else 0
                pos_3d[node] = (x, y, z)
        
        # Prepare edge traces
        edge_traces = []
        if show_edges and G.edges():
            weights = [G[u][v]['weight'] for u, v in G.edges()]
            max_weight = max(weights) if weights else 1
            
            for (u, v), weight in zip(G.edges(), weights):
                x0, y0, z0 = pos_3d[u]
                x1, y1, z1 = pos_3d[v]
                
                # Edge thickness based on inverse distance (closer = thicker)
                width = 3 * (1 - weight/max_weight) + 0.5
                
                edge_trace = go.Scatter3d(
                    x=[x0, x1, None],
                    y=[y0, y1, None],
                    z=[z0, z1, None],
                    mode='lines',
                    line=dict(
                        color='rgba(125, 125, 125, 0.3)',
                        width=width
                    ),
                    hoverinfo='text',
                    hovertext=f'Distance: {weight:.2f}',
                    showlegend=False
                )
                edge_traces.append(edge_trace)
        
        # Prepare node trace
        node_x = []
        node_y = []
        node_z = []
        node_text = []
        node_colors = []
        
        for node in G.nodes():
            x, y, z = pos_3d[node]
            node_x.append(x)
            node_y.append(y)
            node_z.append(z)
            
            # Create hover text with all parameters
            hover_text = f"<b>{node.name}</b><br>"
            for param, value in node.params.items():
                hover_text += f"{param}: {value}<br>"
            node_text.append(hover_text)
            
            # Node colors
            if node_color_param and node_color_param in node.params:
                node_colors.append(node.params[node_color_param])
            else:
                node_colors.append(G.degree(node))
        
        # Create node trace
        node_trace = go.Scatter3d(
            x=node_x,
            y=node_y,
            z=node_z,
            mode='markers+text',
            text=[node.name for node in G.nodes()],
            textposition='top center',
            textfont=dict(size=8),
            hovertext=node_text,
            hoverinfo='text',
            marker=dict(
                size=node_size,
                color=node_colors,
                colorscale='Viridis',
                showscale=True,
                colorbar=dict(
                    title=node_color_param if node_color_param else 'Degree',
                    thickness=15,
                    len=0.7
                ),
                line=dict(color='white', width=0.5)
            ),
            showlegend=False
        )
        
        # Create figure
        fig = go.Figure(data=edge_traces + [node_trace])
        
        # Update layout
        plot_title = title if title else f"3D Context Graph ({len(G.nodes())} contexts)"
        
        fig.update_layout(
            title=dict(
                text=plot_title,
                x=0.5,
                xanchor='center',
                font=dict(size=16, family='Arial Black')
            ),
            scene=dict(
                xaxis=dict(
                    title=list(self.param_specs.keys())[0] if layout == 'params' and len(self.param_specs) >= 3 else 'X',
                    backgroundcolor='rgb(230, 230, 230)',
                    gridcolor='white',
                    showbackground=True
                ),
                yaxis=dict(
                    title=list(self.param_specs.keys())[1] if layout == 'params' and len(self.param_specs) >= 3 else 'Y',
                    backgroundcolor='rgb(230, 230, 230)',
                    gridcolor='white',
                    showbackground=True
                ),
                zaxis=dict(
                    title=list(self.param_specs.keys())[2] if layout == 'params' and len(self.param_specs) >= 3 else 'Z',
                    backgroundcolor='rgb(230, 230, 230)',
                    gridcolor='white',
                    showbackground=True
                ),
                camera=dict(
                    eye=dict(x=1.5, y=1.5, z=1.5)
                )
            ),
            showlegend=False,
            hovermode='closest',
            margin=dict(l=0, r=0, t=40, b=0),
            paper_bgcolor='white',
            plot_bgcolor='white'
        )
        
        return fig
    
    def get_graph_statistics(self) -> Dict[str, Any]:
        """Compute various graph statistics"""
        G = self.graph
        
        stats = {
            'num_contexts': len(self.contexts),
            'num_edges': G.number_of_edges(),
            'density': nx.density(G),
            'is_connected': nx.is_connected(G),
        }
        
        if nx.is_connected(G):
            stats['diameter'] = nx.diameter(G)
            stats['average_shortest_path'] = nx.average_shortest_path_length(G, weight='weight')
        
        # Distance statistics
        all_distances = [d['weight'] for _, _, d in G.edges(data=True)]
        if all_distances:
            stats['min_distance'] = min(all_distances)
            stats['max_distance'] = max(all_distances)
            stats['mean_distance'] = np.mean(all_distances)
            stats['std_distance'] = np.std(all_distances)
        
        return stats


class GoalType(Enum):
    """Types of goals as defined in the GCMDP framework"""
    TERMINAL = "terminal"           # Success if final observation satisfies goal
    LANDMARK = "landmark"            # Success if all landmarks visited (any order)
    ORDERED_LANDMARK = "ordered_landmark"  # Success if landmarks visited in order


@dataclass
class Goal:
    """Represents a goal in a GCMDP"""
    goal_type: GoalType
    target_states: List[str]  # State descriptions or predicates
    name: Optional[str] = None
    metadata: Optional[Dict] = None  # Additional info (e.g., block colors, positions)
    
    def __post_init__(self):
        if self.name is None:
            if self.goal_type == GoalType.TERMINAL:
                self.name = f"reach_{self.target_states[0]}"
            elif self.goal_type == GoalType.ORDERED_LANDMARK:
                self.name = f"seq_{'_'.join(self.target_states)}"
            else:
                self.name = f"visit_{'_'.join(sorted(self.target_states))}"
    
    def __hash__(self):
        # Include goal type and target states in hash
        targets_tuple = tuple(self.target_states)
        return hash((self.goal_type.value, targets_tuple))
    
    def __eq__(self, other):
        if other is None or not isinstance(other, Goal):
            return False
        return (self.goal_type == other.goal_type and 
                self.target_states == other.target_states)
    
    def __repr__(self):
        return f"Goal({self.name})"
    
    def to_dict(self):
        return {
            'name': self.name,
            'goal_type': self.goal_type.value,
            'target_states': self.target_states,
            'metadata': self.metadata
        }


class GoalSpace:
    """
    Manages a space of goals and computes distances between them.
    Enables compositional generalization measurement across goal dimensions.
    """
    
    def __init__(self, goals: List[Goal], distance_metric: str = 'levenshtein'):
        """
        Args:
            goals: List of goals
            distance_metric: 'levenshtein', 'set', or 'custom'
        """
        self.goals = goals
        self.distance_metric = distance_metric
    
    def _levenshtein_distance(self, seq1: List[str], seq2: List[str]) -> int:
        """Compute Levenshtein distance between two sequences"""
        if len(seq1) < len(seq2):
            return self._levenshtein_distance(seq2, seq1)
        
        if len(seq2) == 0:
            return len(seq1)
        
        previous_row = range(len(seq2) + 1)
        for i, c1 in enumerate(seq1):
            current_row = [i + 1]
            for j, c2 in enumerate(seq2):
                # Cost of insertions, deletions, or substitutions
                insertions = previous_row[j + 1] + 1
                deletions = current_row[j] + 1
                substitutions = previous_row[j] + (c1 != c2)
                current_row.append(min(insertions, deletions, substitutions))
            previous_row = current_row
        
        return previous_row[-1]
    
    def compute_distance(self, goal1: Goal, goal2: Goal) -> float:
        """
        Compute distance between two goals.
        
        For compositional generalization:
        - Systematicity: Different orderings of same elements (Levenshtein)
        - Productivity: Different lengths (abs difference in length)
        - Substitutivity: Different elements in same structure
        """
        # Type mismatch gets maximum distance
        if goal1.goal_type != goal2.goal_type:
            return float('inf')
        
        if self.distance_metric == 'levenshtein':
            # Levenshtein distance on target states
            return float(self._levenshtein_distance(goal1.target_states, 
                                                   goal2.target_states))
        
        elif self.distance_metric == 'set':
            # Symmetric difference for unordered goals
            set1 = set(goal1.target_states)
            set2 = set(goal2.target_states)
            return float(len(set1.symmetric_difference(set2)))
        
        else:
            raise ValueError(f"Unknown distance metric: {self.distance_metric}")
    
    def classify_generalization_type(self, goal1: Goal, goal2: Goal) -> List[str]:
        """
        Classify what type of compositional generalization is being tested
        Returns list of generalization types: systematicity, productivity, substitutivity
        """
        types = []
        
        set1 = set(goal1.target_states)
        set2 = set(goal2.target_states)
        
        # Substitutivity: Different elements
        if set1 != set2:
            types.append('substitutivity')
        
        # Productivity: Different lengths
        if len(goal1.target_states) != len(goal2.target_states):
            types.append('productivity')
        
        # Systematicity: Same elements, different order (for ordered goals)
        if (goal1.goal_type == GoalType.ORDERED_LANDMARK and
            goal2.goal_type == GoalType.ORDERED_LANDMARK and
            set1 == set2 and 
            goal1.target_states != goal2.target_states):
            types.append('systematicity')
        
        return types if types else ['same']


@dataclass
class ContextGoalPair:
    """Represents a (context, goal) pair in a GCMDP"""
    context: Context
    goal: Goal
    name: Optional[str] = None
    
    @property
    def params(self):
        return self.context.params | self.goal.metadata
    
    def __post_init__(self):
        if self.name is None:
            self.name = f"{self.context.name}_{self.goal.name}"
    
    def __hash__(self):
        return hash((self.context, self.goal))
    
    def __eq__(self, other):
        if other is None or not isinstance(other, ContextGoalPair):
            return False
        return hash(self) == hash(other)

    def __repr__(self):
        return f"CG({self.context.name}|{self.goal.name})"


class ContextGoalSpace(ContextSpace):
    """
    Manages the full GCMDP space of (context, goal) pairs.
    Computes distances across both dimensions for compositional generalization.
    """
    
    def __init__(
        self,
        context_param_specs: Dict[str, List],
        goals: List[Goal],
        context_distance: str = 'euclidean',
        custom_context_distance: Optional[Callable] = None,
        goal_distance: str = 'levenshtein',
        combine_distances: str = 'sum'  # 'sum', 'max', 'product'
    ) -> None:
        """
        Args:
            context_param_specs: Dict mapping param names to value lists
            goals: List of Goal objects
            context_distance: Distance metric for contexts
            custom_context_distance: Custom distance function for contexts
            goal_distance: Distance metric for goals
            combine_distances: How to combine context and goal distances
        """
        self.param_specs = context_param_specs
        self.goals = goals
        self.context_distance_metric = context_distance
        self.custom_context_distance = custom_context_distance
        self.goal_distance_metric = goal_distance
        self.combine_distances = combine_distances
        
        # Generate contexts
        self.contexts = self._generate_contexts()
        
        # Create goal space
        self.goal_space = GoalSpace(goals, distance_metric=goal_distance)
        
        # Generate all (context, goal) pairs
        self.pairs = self._generate_pairs()
        
        # Build graph
        self.graph = self._build_graph()
    
    def _generate_contexts(self) -> List[Context]:
        """Generate all contexts from parameter specifications"""
        param_names = list(self.param_specs.keys())
        param_values = [self.param_specs[name] for name in param_names]
        
        contexts = []
        for values in product(*param_values):
            params = dict(zip(param_names, values))
            contexts.append(Context(params))
        
        return contexts
    
    def _generate_pairs(self) -> List[ContextGoalPair]:
        """Generate all (context, goal) pairs"""
        pairs = []
        for context in self.contexts:
            for goal in self.goals:
                pairs.append(ContextGoalPair(context, goal))
        return pairs
    
    def _compute_context_distance(self, ctx1: Context, ctx2: Context) -> float:
        """Compute distance between contexts"""
        params1 = np.array([v for v in ctx1.params.values() if isinstance(v, (int, float))])
        params2 = np.array([v for v in ctx2.params.values() if isinstance(v, (int, float))])
        
        if self.context_distance_metric == 'manhattan':
            return np.sum(np.abs(params1 - params2))
        elif self.context_distance_metric == 'euclidean':
            return np.sqrt(np.sum((params1 - params2) ** 2))
        elif self.context_distance_metric == 'hamming':
            return np.sum(params1 != params2)
        elif self.context_distance_metric == 'custom' and self.custom_context_distance is not None:
            return self.custom_context_distance(ctx1, ctx2)
        else:
            raise ValueError(f"Unknown metric: {self.context_distance_metric}")
    
    def compute_distance(
        self,
        pair1: ContextGoalPair,
        pair2: ContextGoalPair,
        return_components: bool = False
    ) -> float:
        """
        Compute distance between two (context, goal) pairs.
        
        Args:
            pair1, pair2: Context-goal pairs
            return_components: If True, return (total, context_dist, goal_dist)
        
        Returns:
            Distance value, or tuple if return_components=True
        """
        ctx_dist = self._compute_context_distance(pair1.context, pair2.context)
        goal_dist = self.goal_space.compute_distance(pair1.goal, pair2.goal)
        
        # Handle infinite goal distance (different goal types)
        if np.isinf(goal_dist):
            total = float('inf')
        elif self.combine_distances == 'sum':
            total = ctx_dist + goal_dist
        elif self.combine_distances == 'max':
            total = max(ctx_dist, goal_dist)
        elif self.combine_distances == 'product':
            total = ctx_dist * goal_dist
        else:
            total = ctx_dist + goal_dist
        
        if return_components:
            return total, ctx_dist, goal_dist
        return total
    
    def _build_graph(self) -> nx.Graph:
        """Build graph where nodes are (context, goal) pairs"""
        G = nx.Graph()
        
        # Add nodes
        for pair in self.pairs:
            G.add_node(pair, 
                context=pair.context.name,
                goal=pair.goal.name,
                **pair.context.params
            )
        
        # Add edges
        for i, pair1 in enumerate(self.pairs):
            for pair2 in self.pairs[i+1:]:
                dist = self.compute_distance(pair1, pair2)
                if not np.isinf(dist):  # Only connect compatible goal types
                    G.add_edge(pair1, pair2, weight=dist)
        
        return G
    
    def get_neighbors(self, pair: ContextGoalPair, 
                     max_distance: float = 2.0) -> List[Tuple[ContextGoalPair, float]]:
        """Get neighboring pairs within max_distance"""
        neighbors = []
        for other_pair in self.pairs:
            if other_pair != pair:
                dist = self.compute_distance(pair, other_pair)
                if dist <= max_distance:
                    neighbors.append((other_pair, dist))
        return sorted(neighbors, key=lambda x: x[1])
    
    def filter_pairs_by_context(self, context: Context) -> List[ContextGoalPair]:
        """Get all pairs with a specific context"""
        return [p for p in self.pairs if p.context == context]
    
    def filter_pairs_by_goal(self, goal: Goal) -> List[ContextGoalPair]:
        """Get all pairs with a specific goal"""
        return [p for p in self.pairs if p.goal == goal]
    
    def visualize(
        self,
        layout: str = 'spring',
        figsize: Tuple[int, int] = (14, 10),
        show_edge_labels: bool = True,
        node_color_param: Optional[str] = None,
        title: Optional[str] = None,
        edge_threshold: Optional[float] = None
    ) -> Tuple[plt.Figure, plt.Axes]:
        """
        Visualize the space using 2D projection.
        Contexts on X-axis, Goals on Y-axis.
        """
        G = self.graph.copy()
        if edge_threshold is not None:
            edges_to_remove = [e for e in G.edges(data=True) if e[2]['weight'] > edge_threshold]
            G.remove_edges_from(edges_to_remove)

        fig, ax = plt.subplots(figsize=figsize)

        if layout == 'spring':
            pos = nx.spring_layout(G, seed=42)
        elif layout == 'circular':
            pos = nx.circular_layout(G)
        elif layout == 'kamada_kawai':
            pos = nx.kamada_kawai_layout(G)
        elif layout == 'spectral':
            pos = nx.spectral_layout(G)
        else:
            raise ValueError(f"Unknown layout: {layout}")
        
        if node_color_param and node_color_param in self.param_specs:
            node_colors = [node.context.params[node_color_param] for node in G.nodes()]
            cmap = plt.cm.viridis
        else:
            node_colors = 'lightblue'
            cmap = None

        nodes = nx.draw_networkx_nodes(
            G, pos,
            node_color=node_colors,
            node_size=800,
            cmap=cmap,
            alpha=0.9,
            ax=ax
        )

        edges = G.edges()
        weights = [G[u][v]['weight'] for u, v in edges]
        if weights:
            max_weight = max(weights)
            edge_widths = [w / max_weight * 5 for w in weights]
            edge_collection = nx.draw_networkx_edges(
                G, pos, 
                width=edge_widths, 
                alpha=0.5, 
                ax=ax
            )
        else:
            edge_collection = None

        labels = {node: node.name for node in G.nodes()}
        nx.draw_networkx_labels(G, pos, labels, font_size=8, ax=ax)
        
        if show_edge_labels and G.edges():
            edge_labels = {(u, v): f"{d['weight']:.1f}" for u, v, d in G.edges(data=True)}
            nx.draw_networkx_edge_labels(G, pos, edge_labels, font_size=6, ax=ax)
        
        if node_color_param and cmap:
            sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=min(node_colors), vmax=max(node_colors)))
            sm.set_array([])
            cbar = plt.colorbar(sm, ax=ax)
            cbar.set_label(node_color_param, rotation=270, labelpad=20)
        
        if title:
            ax.set_title(title, fontsize=14, fontweight='bold')
        else:
            ax.set_title(f"Context Graph ({len(G.nodes())} contexts)", fontsize=14, fontweight='bold')
        
        ax.axis('off')
        
        annot = ax.annotate(
            "", 
            xy=(0,0), 
            xytext=(20,20),textcoords="offset points",
            bbox=dict(boxstyle="round", fc="w"),
            arrowprops=dict(arrowstyle="->")
        )
        annot.set_visible(False)
        hover_func = partial(
            hover, 
            annot=annot, 
            fig=fig, 
            ax=ax, 
            nodes=nodes, 
            edge_collection=edge_collection, 
            G=G, 
            pos=pos
        )
        fig.canvas.mpl_connect("motion_notify_event", hover_func)
        plt.tight_layout()
        return fig, ax

        # pos = {}
        # for pair in self.pairs:
        #     x = context_to_x[pair.context]
        #     y = goal_to_y[pair.goal]
        #     pos[pair] = (x, y)
        
        # # Draw edges if requested
        # if show_edges:
        #     for pair1, pair2 in self.graph.edges():
        #         dist = self.graph[pair1][pair2]['weight']
        #         if dist <= edge_threshold:
        #             x1, y1 = pos[pair1]
        #             x2, y2 = pos[pair2]
        #             alpha = max(0.1, 1 - dist / edge_threshold)
        #             ax.plot([x1, x2], [y1, y2], 'gray', alpha=alpha, linewidth=0.5)
        
        # # Draw nodes
        # for pair in self.pairs:
        #     x, y = pos[pair]
        #     ax.scatter(x, y, s=200, alpha=0.7, c='lightblue', edgecolors='black')
        #     ax.text(x, y, '', ha='center', va='center', fontsize=6)
        
        # # Set labels
        # ax.set_xticks(range(len(self.contexts)))
        # ax.set_xticklabels([ctx.name for ctx in self.contexts], 
        #                   rotation=45, ha='right', fontsize=8)
        # ax.set_yticks(range(len(self.goals)))
        # ax.set_yticklabels([goal.name for goal in self.goals], fontsize=8)
        
        # ax.set_xlabel('Contexts', fontsize=12, fontweight='bold')
        # ax.set_ylabel('Goals', fontsize=12, fontweight='bold')
        # ax.set_title('Context-Goal Space', fontsize=14, fontweight='bold')
        # ax.grid(True, alpha=0.3)
        
        # plt.tight_layout()
        # return fig, ax
    
    def visualize_heatmap(
        self,
        metric: str = 'distance',
        reference_pair: Optional[ContextGoalPair] = None,
        figsize: Tuple[int, int] = (14, 10)
    ) -> Tuple[plt.Figure, plt.Axes]:
        """
        Visualize distances as a heatmap.
        
        Args:
            metric: 'distance' (from reference) or 'context_dist' or 'goal_dist'
            reference_pair: Reference pair for distance calculation
        """
        fig, ax = plt.subplots(figsize=figsize)
        
        n_contexts = len(self.contexts)
        n_goals = len(self.goals)
        
        matrix = np.zeros((n_goals, n_contexts))
        
        if reference_pair is None:
            # Use first pair as reference
            reference_pair = self.pairs[0]
        
        for i, goal in enumerate(self.goals):
            for j, context in enumerate(self.contexts):
                pair = ContextGoalPair(context, goal)
                
                if metric == 'distance':
                    matrix[i, j] = self.compute_distance(reference_pair, pair)
                elif metric == 'context_dist':
                    _, ctx_dist, _ = self.compute_distance(reference_pair, pair, return_components=True)
                    matrix[i, j] = ctx_dist
                elif metric == 'goal_dist':
                    _, _, goal_dist = self.compute_distance(reference_pair, pair, return_components=True)
                    matrix[i, j] = goal_dist
        
        # Replace infinities with NaN for better visualization
        matrix[np.isinf(matrix)] = np.nan
        
        im = ax.imshow(matrix, cmap='viridis', aspect='auto')
        
        ax.set_xticks(range(n_contexts))
        ax.set_xticklabels([ctx.name for ctx in self.contexts], 
                          rotation=45, ha='right', fontsize=8)
        ax.set_yticks(range(n_goals))
        ax.set_yticklabels([goal.name for goal in self.goals], fontsize=8)
        
        ax.set_xlabel('Contexts', fontsize=12, fontweight='bold')
        ax.set_ylabel('Goals', fontsize=12, fontweight='bold')
        
        title = f'{metric.replace("_", " ").title()}'
        if reference_pair:
            title += f' from {reference_pair}'
        ax.set_title(title, fontsize=14, fontweight='bold')
        
        plt.colorbar(im, ax=ax, label=metric)
        plt.tight_layout()
        
        return fig, ax
    
    def get_graph_statistics(self) -> Dict[str, Any]:
        """Compute graph statistics"""
        G = self.graph
        
        stats = {
            'num_contexts': len(self.contexts),
            'num_goals': len(self.goals),
            'num_pairs': len(self.pairs),
            'num_edges': G.number_of_edges(),
            'density': nx.density(G),
            'is_connected': nx.is_connected(G),
        }
        
        # Connected components (might be multiple due to incompatible goal types)
        stats['num_components'] = nx.number_connected_components(G)
        
        # Distance statistics
        all_distances = [d['weight'] for _, _, d in G.edges(data=True) 
                        if not np.isinf(d['weight'])]
        if all_distances:
            stats['min_distance'] = min(all_distances)
            stats['max_distance'] = max(all_distances)
            stats['mean_distance'] = np.mean(all_distances)
            stats['std_distance'] = np.std(all_distances)
        
        return stats