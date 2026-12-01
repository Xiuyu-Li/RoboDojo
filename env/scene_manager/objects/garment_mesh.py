"""Normalize the PhysX surface mesh while preserving render vertex indices."""

import numpy as np


def weld_surface_vertices(points, triangles):
    """Merge coincident vertices and map each render index to its simulation index."""
    _, first_indices, inverse = np.unique(points, axis=0, return_index=True, return_inverse=True)
    original_order = np.argsort(first_indices)
    render_to_simulation = np.argsort(original_order)[inverse]
    simulation_triangles = render_to_simulation[triangles]
    if np.any(np.diff(np.sort(simulation_triangles, axis=1), axis=1) == 0):
        raise ValueError("Welding coincident garment vertices would collapse a simulation triangle")
    return points[first_indices[original_order]], simulation_triangles, render_to_simulation
