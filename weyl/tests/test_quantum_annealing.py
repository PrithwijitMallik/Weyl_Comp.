
import numpy as np
import pytest

from weyl.quantum.computing.quantum_annealing import (
    _validate_graph,
    calculate_cut_value,
    exact_max_cut,
    annealing_schedule,
    build_mixer_hamiltonian,
    build_problem_hamiltonian,
    build_annealing_hamiltonian,
    prepare_initial_state,
    simulate_quantum_annealing,
    sample_quantum_annealing,
    run_quantum_annealing,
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
        (2, [(0, 1, 2)]),
    ],
)
def test_invalid_graphs(n, edges):
    with pytest.raises(ValueError):
        _validate_graph(n, edges)


def test_cut_value():
    assert calculate_cut_value(
        (0, 1, 0), [(0, 1), (1, 2)]
    ) == 2


def test_exact_max_cut_triangle():
    result = exact_max_cut(
        3, [(0, 1), (1, 2), (0, 2)]
    )
    assert result["cut_value"] == 2


def test_exact_max_cut_single_edge():
    result = exact_max_cut(2, [(0, 1)])
    assert result["cut_value"] == 1


def test_annealing_schedule_start():
    a, b = annealing_schedule(0)
    assert a == 1
    assert b == 0


def test_annealing_schedule_end():
    a, b = annealing_schedule(1)
    assert a == 0
    assert b == 1


def test_annealing_schedule_midpoint():
    a, b = annealing_schedule(0.5)
    assert a == pytest.approx(0.5)
    assert b == pytest.approx(0.5)


@pytest.mark.parametrize("s", [-0.1, 1.1, np.nan, np.inf])
def test_invalid_schedule(s):
    with pytest.raises(ValueError):
        annealing_schedule(s)


def test_mixer_hamiltonian_shape():
    hamiltonian = build_mixer_hamiltonian(2)
    assert hamiltonian.shape == (4, 4)


def test_mixer_hamiltonian_is_hermitian():
    hamiltonian = build_mixer_hamiltonian(3)
    assert np.allclose(hamiltonian, hamiltonian.conj().T)


def test_mixer_ground_state_is_initial_state():
    hamiltonian = build_mixer_hamiltonian(2)
    state = prepare_initial_state(2)
    energy = np.vdot(state, hamiltonian @ state).real
    assert energy == pytest.approx(-2.0)


def test_problem_hamiltonian_diagonal():
    hamiltonian = build_problem_hamiltonian(2, [(0, 1)])
    assert np.allclose(
        np.diag(hamiltonian),
        [0, -1, -1, 0],
    )


def test_problem_hamiltonian_is_hermitian():
    hamiltonian = build_problem_hamiltonian(
        3, [(0, 1), (1, 2)]
    )
    assert np.allclose(hamiltonian, hamiltonian.conj().T)


def test_problem_ground_energy_matches_max_cut():
    hamiltonian = build_problem_hamiltonian(
        3, [(0, 1), (1, 2), (0, 2)]
    )
    assert np.min(np.linalg.eigvalsh(hamiltonian)) == pytest.approx(-2)


def test_annealing_hamiltonian_endpoints():
    mixer = build_mixer_hamiltonian(2)
    problem = build_problem_hamiltonian(2, [(0, 1)])

    assert np.allclose(
        build_annealing_hamiltonian(2, [(0, 1)], 0),
        mixer,
    )
    assert np.allclose(
        build_annealing_hamiltonian(2, [(0, 1)], 1),
        problem,
    )


def test_initial_state_is_normalized():
    state = prepare_initial_state(3)
    assert np.isclose(np.linalg.norm(state), 1.0)
    assert np.allclose(np.abs(state) ** 2, 1 / 8)


def test_simulation_preserves_norm():
    result = simulate_quantum_annealing(
        2, [(0, 1)], total_time=2, time_steps=20
    )
    assert result["norm"] == pytest.approx(1.0)
    assert np.isclose(np.linalg.norm(result["state"]), 1.0)


def test_simulation_probability_distribution():
    result = simulate_quantum_annealing(
        2, [(0, 1)], total_time=2, time_steps=20
    )
    probabilities = result["probabilities"]
    assert np.all(probabilities >= 0)
    assert probabilities.sum() == pytest.approx(1.0)


def test_simulation_expected_cut_range():
    result = simulate_quantum_annealing(
        3, [(0, 1), (1, 2)], total_time=2, time_steps=20
    )
    assert 0 <= result["expected_cut"] <= 2


def test_simulation_reports_exact_solution():
    result = simulate_quantum_annealing(
        3, [(0, 1), (1, 2), (0, 2)],
        total_time=2, time_steps=20,
    )
    assert result["exact_cut"] == 2
    assert result["optimal_probability"] >= 0
    assert result["optimal_probability"] <= 1


def test_simulation_history_length():
    result = simulate_quantum_annealing(
        2, [(0, 1)], total_time=2, time_steps=15
    )
    assert len(result["history"]) == 15
    assert len(result["schedule"]) == 15


def test_sampling_total_shots():
    result = simulate_quantum_annealing(
        2, [(0, 1)], total_time=2, time_steps=20
    )
    counts = sample_quantum_annealing(
        result, [(0, 1)], shots=300, seed=42
    )
    assert sum(counts.values()) == 300


def test_sampling_reproducible():
    result = simulate_quantum_annealing(
        2, [(0, 1)], total_time=2, time_steps=20
    )
    first = sample_quantum_annealing(
        result, [(0, 1)], shots=100, seed=7
    )
    second = sample_quantum_annealing(
        result, [(0, 1)], shots=100, seed=7
    )
    assert first == second


def test_run_quantum_annealing_result():
    result = run_quantum_annealing(
        2, [(0, 1)],
        total_time=2,
        time_steps=20,
        shots=100,
        seed=42,
    )
    assert result["exact_cut"] == 1
    assert result["best_sample_cut"] == 1
    assert sum(result["counts"].values()) == 100


def test_invalid_simulation_options():
    with pytest.raises(ValueError):
        simulate_quantum_annealing(2, [(0, 1)], total_time=0)

    with pytest.raises(ValueError):
        simulate_quantum_annealing(2, [(0, 1)], time_steps=0)

    with pytest.raises(ValueError):
        simulate_quantum_annealing(2, [])


def test_invalid_shots():
    result = simulate_quantum_annealing(
        2, [(0, 1)], total_time=2, time_steps=10
    )
    with pytest.raises(ValueError):
        sample_quantum_annealing(result, [(0, 1)], shots=0)
