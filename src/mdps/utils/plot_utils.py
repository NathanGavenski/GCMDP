import networkx as nx
from matplotlib import pyplot as plt


def update_annot(ind, G, pos, annot):
    # ind["ind"] contains the indices of the nodes that are hovered
    # We take the first one
    idx = ind["ind"][0]
    # Get the node object corresponding to this index
    # Note: G.nodes() order must match the drawing order. 
    # nx.draw_networkx_nodes draws nodes in the order of G.nodes()
    node = list(G.nodes())[idx]
    xy = pos[node]
    annot.xy = xy
    
    text = f"{node.name}\n"
    text += "\n".join([f"{k}: {v}" for k, v in node.params.items()])
    
    annot.set_text(text)
    # annot.get_bbox_patch().set_facecolor(cmap(norm(c[idx])))
    annot.get_bbox_patch().set_alpha(0.9)

def update_annot_edge(ind, G, pos, annot):
    idx = ind["ind"][0]
    edge = list(G.edges())[idx]
    u, v = edge
    weight = G[u][v]['weight']
    
    # Position annotation at the midpoint of the edge or cursor
    # Let's use the cursor position for edges usually, or midpoint
    # For simplicity, let's use the event position if passed, or midpoint
    # But update_annot takes ind. Let's rely on annot.xy being set before or use midpoint.
    
    # Calculate midpoint
    pos_u = pos[u]
    pos_v = pos[v]
    midpoint = (pos_u + pos_v) / 2
    annot.xy = midpoint
    
    text = f"Edge: {u.name} - {v.name}\nDistance: {weight:.2f}"
    annot.set_text(text)
    annot.get_bbox_patch().set_alpha(0.9)

def hover(event, annot, fig, ax, nodes, edge_collection, G, pos):
    vis = annot.get_visible()
    if event.inaxes == ax:
        # Check nodes first
        cont_node, ind_node = nodes.contains(event)
        if cont_node:
            update_annot(ind_node, G, pos, annot)
            annot.set_visible(True)
            fig.canvas.draw_idle()
            return

        # Check edges
        if edge_collection:
            cont_edge, ind_edge = edge_collection.contains(event)
            if cont_edge:
                update_annot_edge(ind_edge, G, pos, annot)
                annot.set_visible(True)
                fig.canvas.draw_idle()
                return

        if vis:
            annot.set_visible(False)
            fig.canvas.draw_idle()
