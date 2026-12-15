
import numpy as np
import pytest

from weyl.quantum.computing.qaoa import (
    _validate_graph,
    calculate_cut_value,
    exact_max_cut,
    prepare_initial_state,
    apply_cost_unitary,
    apply_mixer_unitary,
    qaoa_state,
    qaoa_energy,
    sample_qaoa,
    run_qaoa,
)


def test_graph_validation():
    assert _validate_graph(3, [(0, 1), (2, 1)]) == [(0, 1), (1, 2)]


@pytest.mark.parametrize(
    "n,edges",
    [
        (0, [(0, 1)]),
        (2, [(0, 2)]),
        (2, [(0, 0)]),
        (2, [(0, 1), (1, 0)]),
        (2, [(0, 1, 0)]),
    ],
)
def test_invalid_graphs(n, edges):
    with pytest.raises(ValueError):
        _validate_graph(n, edges)


def test_cut_value():
    assert calculate_cut_value((0, 1, 0), [(0, 1), (1, 2)]) == 2


def test_exact_max_cut_triangle():
    result = exact_max_cut(3, [(0, 1), (1, 2), (0, 2)])
    assert result["cut_value"] == 2


def test_exact_max_cut_single_edge():
    result = exact_max_cut(2, [(0, 1)])
    assert result["cut_value"] == 1


def test_initial_state_is_uniform():
    state = prepare_initial_state(3)
    assert np.allclose(np.abs(state) ** 2, 1 / 8)
    assert np.isclose(np.linalg.norm(state), 1.0)


def test_cost_unitary_preserves_norm():
    state = prepare_initial_state(2)
    result = apply_cost_unitary(state, [(0, 1)], 0.7)
    assert np.isclose(np.linalg.norm(result), 1.0)


def test_cost_unitary_phase():
    state = np.array([0, 1, 0, 0], dtype=complex)
    result = apply_cost_unitary(state, [(0, 1)], np.pi / 2)
    assert np.allclose(result, np.array([0, -1j, 0, 0]))


def test_mixer_preserves_norm():
    state = prepare_initial_state(3)
    result = apply_mixer_unitary(state, 0.4, 3)
    assert np.isclose(np.linalg.norm(result), 1.0)


def test_mixer_on_zero_state():
    state = np.array([1, 0], dtype=complex)
    result = apply_mixer_unitary(state, np.pi / 4, 1)
    assert np.allclose(result, [1 / np.sqrt(2), -1j / np.sqrt(2)])


def test_qaoa_state_is_normalized():
    state = qaoa_state(3, [(0, 1), (1, 2)], [0.4], [0.2])
    assert np.isclose(np.linalg.norm(state), 1.0)


def test_qaoa_state_parameter_layers():
    state = qaoa_state(
        2, [(0, 1)], [0.2, 0.4], [0.1, 0.3]
    )
    assert state.shape == (4,)


def test_qaoa_energy_range():
    energy = qaoa_energy(3, [(0, 1), (1, 2)], [0.4], [0.2])
    assert 0 <= energy <= 2


def test_qaoa_energy_single_edge():
    energy = qaoa_energy(2, [(0, 1)], [0.5], [0.3])
    assert 0 <= energy <= 1


def test_sampling_total_shots():
    counts = sample_qaoa(
        2, [(0, 1)], [0.5], [0.3], shots=500, seed=12
    )
    assert sum(counts.values()) == 500


def test_sampling_bitstring_length():
    counts = sample_qaoa(
        3, [(0, 1), (1, 2)], [0.4], [0.2], shots=50, seed=3
    )
    assert all(len(bits) == 3 for bits in counts)


def test_sampling_reproducible():
    first = sample_qaoa(2, [(0, 1)], [0.5], [0.3], 100, seed=7)
    second = sample_qaoa(2, [(0, 1)], [0.5], [0.3], 100, seed=7)
    assert first == second


def test_run_qaoa_result_structure():
    result = run_qaoa(
        2, [(0, 1)], layers=1, max_iterations=3, seed=5
    )
    assert "expected_cut" in result
    assert "exact_cut" in result
    assert "gammas" in result
    assert "betas" in result
    assert "state" in result
    assert len(result["history"]) == result["iterations"]


def test_run_qaoa_energy_is_valid():
    result = run_qaoa(
        2, [(0, 1)], layers=1, max_iterations=10, seed=5
    )
    assert 0 <= result["expected_cut"] <= 1
    assert result["exact_cut"] == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"layers": 0},
        {"max_iterations": 0},
        {"learning_rate": 0},
        {"tolerance": -1},
    ],
)
def test_run_qaoa_invalid_options(kwargs):
    with pytest.raises(ValueError):
        run_qaoa(2, [(0, 1)], **kwargs)


def test_invalid_state_dimensions():
    with pytest.raises(ValueError):
        apply_cost_unitary(np.ones(3), [(0, 1)], 0.2, 2)

    with pytest.raises(ValueError):
        apply_mixer_unitary(np.ones(3), 0.2, 2)


def test_empty_graph_rejected_by_optimizer():
    with pytest.raises(ValueError):
        run_qaoa(2, [], max_iterations=2)


def test_invalid_shots():
    with pytest.raises(ValueError):
        sample_qaoa(2, [(0, 1)], [0.2], [0.3], shots=0)
