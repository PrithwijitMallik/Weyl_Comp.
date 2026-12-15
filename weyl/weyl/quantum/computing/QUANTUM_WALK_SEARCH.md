# Quantum Walk Search

## Overview

Quantum Walk Search implements a discrete-time coined quantum walk
on an undirected graph.

The algorithm evolves a quantum state over directed edges and uses
a marked-vertex phase oracle to distinguish target vertices.

Unlike ordinary Grover search, this approach explicitly incorporates
the topology of a graph.

## Mathematical model

Let G = (V, E) be an undirected graph.

For each undirected edge {u, v}, define two directed-edge basis states:

    |u, v> and |v, u>

The Hilbert space is:

    H = span{|u, v> : {u, v} in E}

The initial state is the uniform superposition over directed edges:

    |psi_0> = 1/sqrt(2|E|) sum_(u,v) |u,v>

### Marked-vertex oracle

For a marked vertex set M, the oracle is:

    O|u,v> = -|u,v>   if u is in M
             |u,v>   otherwise

### Local Grover coin

At a vertex u with degree d(u), the local coin acts on its outgoing
edge amplitudes as:

    C_u = 2/d(u) J_d - I_d

where J_d is the all-ones matrix.

This degree-dependent construction supports irregular graphs.

### Flip-flop shift

The shift operator reverses each directed edge:

    S|u,v> = |v,u>

It is unitary and satisfies:

    S^2 = I

### Search iteration

One iteration is:

    U = S C O

The state after t iterations is:

    |psi_t> = U^t |psi_0>

The probability of measuring vertex u is obtained by summing the
probabilities of all directed edges originating at u:

    P(u) = sum_(v adjacent to u) |<u,v|psi_t>|^2

## Implementation

The module provides:

- `build_directed_edge_space`
- `initialize_walk_state`
- `apply_marked_vertex_oracle`
- `apply_grover_coin`
- `apply_flip_flop_shift`
- `calculate_vertex_probabilities`
- `simulate_quantum_walk_search`
- `sample_vertex_measurements`
- `run_quantum_walk_search`

## Example

```python
from weyl.quantum.computing.quantum_walk_search import (
    simulate_quantum_walk_search,
    run_quantum_walk_search,
)

# Four-vertex cycle graph.
graph = [
    [1, 3],
    [0, 2],
    [1, 3],
    [0, 2],
]

result = simulate_quantum_walk_search(
    graph=graph,
    marked_vertices=[0],
    iterations=5,
)

print("Vertex probabilities:", result["vertex_probabilities"])
print("Marked probability:", result["marked_probability"])
print("State norm:", result["norm"])

sampled = run_quantum_walk_search(
    graph=graph,
    marked_vertices=[0],
    iterations=5,
    shots=1000,
    seed=42,
)

print("Measurement counts:", sampled["counts"])