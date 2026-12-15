"""Graph-based coined quantum walk search.

The Hilbert space is spanned by directed edges (u, v) of an
undirected graph. Each undirected edge contributes two directed
basis states.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


Graph = Sequence[Sequence[int]]
Arc = tuple[int, int]


def _validate_graph(graph: Graph) -> tuple[tuple[int, ...], ...]:
    """Validate an undirected simple graph represented by adjacency lists."""
    if not isinstance(graph, Sequence) or isinstance(graph, (str, bytes)):
        raise ValueError("Graph must be a sequence of adjacency lists.")

    number_of_vertices = len(graph)
    if number_of_vertices < 2:
        raise ValueError("Graph must contain at least two vertices.")

    adjacency: list[tuple[int, ...]] = []

    for vertex, neighbors in enumerate(graph):
        if not isinstance(neighbors, Sequence) or isinstance(
            neighbors, (str, bytes)
        ):
            raise ValueError("Each adjacency list must be a sequence.")

        neighbor_list = tuple(neighbors)

        if not neighbor_list:
            raise ValueError("Isolated vertices are not supported.")

        if len(set(neighbor_list)) != len(neighbor_list):
            raise ValueError("Duplicate edges are not allowed.")

        for neighbor in neighbor_list:
            if (
                isinstance(neighbor, (bool, np.bool_))
                or not isinstance(neighbor, (int, np.integer))
            ):
                raise ValueError("Vertex indices must be integers.")

            if neighbor < 0 or neighbor >= number_of_vertices:
                raise ValueError("A neighbor index is outside the graph.")

            if neighbor == vertex:
                raise ValueError("Self-loops are not supported.")

        adjacency.append(tuple(int(v) for v in neighbor_list))

    for vertex, neighbors in enumerate(adjacency):
        for neighbor in neighbors:
            if vertex not in adjacency[neighbor]:
                raise ValueError("Graph must be undirected and symmetric.")

    return tuple(adjacency)


def _validate_marked_vertices(
    marked_vertices: Sequence[int],
    number_of_vertices: int,
) -> tuple[int, ...]:
    """Validate the set of marked graph vertices."""
    if isinstance(marked_vertices, (str, bytes)):
        raise ValueError("Marked vertices must be a sequence of indices.")

    try:
        marked = tuple(marked_vertices)
    except TypeError as exc:
        raise ValueError("Marked vertices must be iterable.") from exc

    if not marked:
        raise ValueError("At least one marked vertex is required.")

    for vertex in marked:
        if (
            isinstance(vertex, (bool, np.bool_))
            or not isinstance(vertex, (int, np.integer))
        ):
            raise ValueError("Marked vertex indices must be integers.")

        if vertex < 0 or vertex >= number_of_vertices:
            raise ValueError("A marked vertex is outside the graph.")

    if len(set(marked)) != len(marked):
        raise ValueError("Marked vertices must be unique.")

    return tuple(int(vertex) for vertex in marked)


def build_directed_edge_space(graph: Graph) -> dict:
    """Construct the directed-edge basis and reverse-edge mapping."""
    adjacency = _validate_graph(graph)

    arcs: list[Arc] = []
    arc_index: dict[Arc, int] = {}

    for vertex, neighbors in enumerate(adjacency):
        for neighbor in neighbors:
            arc_index[(vertex, neighbor)] = len(arcs)
            arcs.append((vertex, neighbor))

    reverse_indices = np.empty(len(arcs), dtype=int)

    for index, (source, target) in enumerate(arcs):
        reverse_indices[index] = arc_index[(target, source)]

    return {
        "adjacency": adjacency,
        "arcs": tuple(arcs),
        "arc_index": arc_index,
        "reverse_indices": reverse_indices,
        "number_of_vertices": len(adjacency),
        "number_of_arcs": len(arcs),
        "number_of_edges": len(arcs) // 2,
    }


def initialize_walk_state(graph: Graph) -> np.ndarray:
    """Prepare a uniform superposition over all directed edges."""
    space = build_directed_edge_space(graph)
    dimension = space["number_of_arcs"]

    return np.ones(dimension, dtype=complex) / np.sqrt(dimension)


def apply_marked_vertex_oracle(
    state: np.ndarray,
    graph: Graph,
    marked_vertices: Sequence[int],
) -> np.ndarray:
    """Flip the phase of every directed edge originating at a marked vertex."""
    vector = np.asarray(state, dtype=complex)

    space = build_directed_edge_space(graph)

    if vector.ndim != 1 or vector.size != space["number_of_arcs"]:
        raise ValueError("State dimension must match the directed-edge space.")

    if not np.all(np.isfinite(vector)):
        raise ValueError("State must contain finite values.")

    marked = _validate_marked_vertices(
        marked_vertices, space["number_of_vertices"]
    )

    result = vector.copy()

    for index, (source, _) in enumerate(space["arcs"]):
        if source in marked:
            result[index] *= -1.0

    return result


def apply_grover_coin(state: np.ndarray, graph: Graph) -> np.ndarray:
    """Apply a local Grover diffusion coin at every graph vertex.

    For a vertex of degree d, its local coin is

        C_d = 2/d J_d - I_d.

    This supports non-regular graphs because each vertex uses its
    own degree-dependent coin.
    """
    vector = np.asarray(state, dtype=complex)
    space = build_directed_edge_space(graph)

    if vector.ndim != 1 or vector.size != space["number_of_arcs"]:
        raise ValueError("State dimension must match the directed-edge space.")

    if not np.all(np.isfinite(vector)):
        raise ValueError("State must contain finite values.")

    result = np.zeros_like(vector)

    for vertex, neighbors in enumerate(space["adjacency"]):
        indices = [space["arc_index"][(vertex, neighbor)] for neighbor in neighbors]
        local_amplitudes = vector[indices]
        degree = len(indices)

        result[indices] = (
            2.0 * np.sum(local_amplitudes) / degree
            - local_amplitudes
        )

    return result


def apply_flip_flop_shift(state: np.ndarray, graph: Graph) -> np.ndarray:
    """Reverse every directed edge: |u,v> becomes |v,u>."""
    vector = np.asarray(state, dtype=complex)
    space = build_directed_edge_space(graph)

    if vector.ndim != 1 or vector.size != space["number_of_arcs"]:
        raise ValueError("State dimension must match the directed-edge space.")

    if not np.all(np.isfinite(vector)):
        raise ValueError("State must contain finite values.")

    result = np.empty_like(vector)
    result[space["reverse_indices"]] = vector

    return result


def calculate_vertex_probabilities(
    state: np.ndarray,
    graph: Graph,
) -> np.ndarray:
    """Sum directed-edge probabilities by their originating vertex."""
    vector = np.asarray(state, dtype=complex)
    space = build_directed_edge_space(graph)

    if vector.ndim != 1 or vector.size != space["number_of_arcs"]:
        raise ValueError("State dimension must match the directed-edge space.")

    if not np.all(np.isfinite(vector)):
        raise ValueError("State must contain finite values.")

    probabilities = np.zeros(space["number_of_vertices"], dtype=float)

    for index, (source, _) in enumerate(space["arcs"]):
        probabilities[source] += abs(vector[index]) ** 2

    return probabilities


def simulate_quantum_walk_search(
    graph: Graph,
    marked_vertices: Sequence[int],
    iterations: int,
) -> dict:
    """Simulate coined quantum walk search on an undirected graph.

    One iteration applies the marked-vertex oracle, local Grover coin,
    and flip-flop shift, in that order:

        U = S C O

    The initial state is the uniform superposition over directed edges.
    """
    adjacency = _validate_graph(graph)
    marked = _validate_marked_vertices(marked_vertices, len(adjacency))

    if (
        isinstance(iterations, (bool, np.bool_))
        or not isinstance(iterations, (int, np.integer))
        or iterations < 0
    ):
        raise ValueError("iterations must be a non-negative integer.")

    state = initialize_walk_state(adjacency)
    initial_state = state.copy()

    initial_vertex_probabilities = calculate_vertex_probabilities(
        state, adjacency
    )
    initial_marked_probability = float(
        np.sum(initial_vertex_probabilities[list(marked)])
    )

    history = [state.copy()]
    probability_history = [initial_vertex_probabilities.copy()]

    for _ in range(int(iterations)):
        state = apply_marked_vertex_oracle(state, adjacency, marked)
        state = apply_grover_coin(state, adjacency)
        state = apply_flip_flop_shift(state, adjacency)

        history.append(state.copy())
        probability_history.append(
            calculate_vertex_probabilities(state, adjacency)
        )

    vertex_probabilities = calculate_vertex_probabilities(state, adjacency)
    marked_probability = float(np.sum(vertex_probabilities[list(marked)]))

    return {
        "state": state,
        "initial_state": initial_state,
        "vertex_probabilities": vertex_probabilities,
        "initial_vertex_probabilities": initial_vertex_probabilities,
        "marked_vertices": marked,
        "initial_marked_probability": initial_marked_probability,
        "marked_probability": marked_probability,
        "iterations": int(iterations),
        "history": history,
        "probability_history": probability_history,
        "norm": float(np.linalg.norm(state)),
        "number_of_vertices": len(adjacency),
        "number_of_edges": sum(map(len, adjacency)) // 2,
    }


def sample_vertex_measurements(
    probabilities: np.ndarray,
    shots: int = 1000,
    seed: int | None = None,
) -> dict[int, int]:
    """Sample measured graph vertices from a probability distribution."""
    probs = np.asarray(probabilities, dtype=float)

    if probs.ndim != 1 or probs.size < 2:
        raise ValueError("Probabilities must be a one-dimensional vector.")

    if not np.all(np.isfinite(probs)) or np.any(probs < 0):
        raise ValueError("Probabilities must be finite and non-negative.")

    if not np.isclose(np.sum(probs), 1.0, atol=1e-10):
        raise ValueError("Probabilities must sum to one.")

    if (
        isinstance(shots, (bool, np.bool_))
        or not isinstance(shots, (int, np.integer))
        or shots <= 0
    ):
        raise ValueError("shots must be a positive integer.")

    rng = np.random.default_rng(seed)
    outcomes = rng.choice(len(probs), size=int(shots), p=probs)

    unique, counts = np.unique(outcomes, return_counts=True)
    return {int(vertex): int(count) for vertex, count in zip(unique, counts)}


def run_quantum_walk_search(
    graph: Graph,
    marked_vertices: Sequence[int],
    iterations: int,
    shots: int = 1000,
    seed: int | None = None,
) -> dict:
    """Run quantum walk search and sample the measured vertices."""
    result = simulate_quantum_walk_search(
        graph=graph,
        marked_vertices=marked_vertices,
        iterations=iterations,
    )

    result["counts"] = sample_vertex_measurements(
        result["vertex_probabilities"],
        shots=shots,
        seed=seed,
    )
    result["shots"] = int(shots)

    return result