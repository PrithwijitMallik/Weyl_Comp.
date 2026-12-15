import numpy as np
import pytest

from weyl.quantum.computing.quantum_walk_search import (
    build_directed_edge_space,
    initialize_walk_state,
    apply_marked_vertex_oracle,
    apply_grover_coin,
    apply_flip_flop_shift,
    calculate_vertex_probabilities,
    simulate_quantum_walk_search,
    sample_vertex_measurements,
    run_quantum_walk_search,
)


CYCLE_4 = [
    [1, 3],
    [0, 2],
    [1, 3],
    [0, 2],
]

PATH_3 = [
    [1],
    [0, 2],
    [1],
]


def test_directed_edge_space_counts_edges():
    space = build_directed_edge_space(CYCLE_4)

    assert space["number_of_vertices"] == 4
    assert space["number_of_edges"] == 4
    assert space["number_of_arcs"] == 8


def test_reverse_mapping_is_an_involution():
    space = build_directed_edge_space(CYCLE_4)
    reverse = space["reverse_indices"]

    assert np.array_equal(reverse[reverse], np.arange(len(reverse)))


def test_initial_state_is_normalized():
    state = initialize_walk_state(CYCLE_4)
    assert np.isclose(np.linalg.norm(state), 1.0)


def test_initial_state_is_uniform():
    state = initialize_walk_state(CYCLE_4)
    assert np.allclose(np.abs(state) ** 2, 1 / 8)


def test_oracle_flips_only_marked_sources():
    state = initialize_walk_state(CYCLE_4)
    result = apply_marked_vertex_oracle(state, CYCLE_4, [1])

    space = build_directed_edge_space(CYCLE_4)

    for index, (source, _) in enumerate(space["arcs"]):
        expected = -state[index] if source == 1 else state[index]
        assert np.isclose(result[index], expected)


def test_oracle_preserves_norm():
    state = initialize_walk_state(CYCLE_4)
    result = apply_marked_vertex_oracle(state, CYCLE_4, [1, 3])

    assert np.isclose(np.linalg.norm(result), 1.0)


def test_grover_coin_preserves_norm():
    state = initialize_walk_state(CYCLE_4)
    result = apply_grover_coin(state, CYCLE_4)

    assert np.isclose(np.linalg.norm(result), 1.0)


def test_grover_coin_on_uniform_local_state():
    state = initialize_walk_state(CYCLE_4)
    result = apply_grover_coin(state, CYCLE_4)

    assert np.allclose(result, state)


def test_grover_coin_supports_irregular_graph():
    state = initialize_walk_state(PATH_3)
    result = apply_grover_coin(state, PATH_3)

    assert np.isclose(np.linalg.norm(result), 1.0)


def test_flip_flop_shift_is_involution():
    state = initialize_walk_state(CYCLE_4)

    once = apply_flip_flop_shift(state, CYCLE_4)
    twice = apply_flip_flop_shift(once, CYCLE_4)

    assert np.allclose(twice, state)


def test_flip_flop_shift_preserves_norm():
    state = initialize_walk_state(CYCLE_4)
    result = apply_flip_flop_shift(state, CYCLE_4)

    assert np.isclose(np.linalg.norm(result), 1.0)


def test_vertex_probabilities_sum_to_one():
    state = initialize_walk_state(CYCLE_4)
    probabilities = calculate_vertex_probabilities(state, CYCLE_4)

    assert np.isclose(np.sum(probabilities), 1.0)


def test_initial_vertex_probabilities_are_uniform_on_cycle():
    state = initialize_walk_state(CYCLE_4)
    probabilities = calculate_vertex_probabilities(state, CYCLE_4)

    assert np.allclose(probabilities, [0.25] * 4)


def test_simulation_zero_iterations():
    result = simulate_quantum_walk_search(CYCLE_4, [0], iterations=0)

    assert result["iterations"] == 0
    assert len(result["history"]) == 1
    assert np.isclose(result["marked_probability"], 0.25)


def test_simulation_history_length():
    result = simulate_quantum_walk_search(CYCLE_4, [0], iterations=5)

    assert len(result["history"]) == 6
    assert len(result["probability_history"]) == 6


def test_simulation_preserves_norm():
    result = simulate_quantum_walk_search(CYCLE_4, [0], iterations=5)

    assert np.isclose(result["norm"], 1.0)
    assert np.isclose(np.sum(result["vertex_probabilities"]), 1.0)


def test_simulation_supports_multiple_marked_vertices():
    result = simulate_quantum_walk_search(CYCLE_4, [0, 2], iterations=2)

    assert result["marked_vertices"] == (0, 2)
    assert 0 <= result["marked_probability"] <= 1


@pytest.mark.parametrize("iterations", [-1, 1.5, True])
def test_simulation_rejects_invalid_iterations(iterations):
    with pytest.raises(ValueError):
        simulate_quantum_walk_search(CYCLE_4, [0], iterations)


@pytest.mark.parametrize(
    "graph",
    [
        [],
        [[1], [0, 2]],
        [[0, 1], [0]],
        [[1], [0, 0]],
        [[1], [0, 2], [1, 3]],
        [[1.5], [0]],
    ],
)
def test_invalid_graphs_are_rejected(graph):
    with pytest.raises(ValueError):
        build_directed_edge_space(graph)


@pytest.mark.parametrize(
    "marked",
    [
        [],
        [-1],
        [4],
        [1.5],
        [True],
        [1, 1],
    ],
)
def test_invalid_marked_vertices_are_rejected(marked):
    with pytest.raises(ValueError):
        simulate_quantum_walk_search(CYCLE_4, marked, iterations=1)


def test_sampling_returns_requested_shots():
    counts = sample_vertex_measurements(
        np.array([0.25, 0.25, 0.25, 0.25]),
        shots=500,
        seed=42,
    )

    assert sum(counts.values()) == 500


def test_sampling_is_reproducible():
    probabilities = np.array([0.1, 0.2, 0.3, 0.4])

    first = sample_vertex_measurements(probabilities, 200, seed=10)
    second = sample_vertex_measurements(probabilities, 200, seed=10)

    assert first == second


@pytest.mark.parametrize(
    "probabilities",
    [
        np.array([0.5, 0.4]),
        np.array([-0.1, 1.1]),
        np.array([0.2, 0.2, 0.2]),
        np.array([np.nan, 0.0]),
    ],
)
def test_sampling_rejects_invalid_probabilities(probabilities):
    with pytest.raises(ValueError):
        sample_vertex_measurements(probabilities)


@pytest.mark.parametrize("shots", [0, -1, 1.5, True])
def test_sampling_rejects_invalid_shots(shots):
    with pytest.raises(ValueError):
        sample_vertex_measurements([0.5, 0.5], shots=shots)


def test_run_search_returns_measurement_counts():
    result = run_quantum_walk_search(
        CYCLE_4,
        marked_vertices=[0],
        iterations=3,
        shots=100,
        seed=42,
    )

    assert sum(result["counts"].values()) == 100
    assert result["shots"] == 100
