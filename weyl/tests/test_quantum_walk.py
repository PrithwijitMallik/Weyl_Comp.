import numpy as np
import pytest

from weyl.quantum.computing.quantum_walk import (
    simulate_quantum_walk,
)


def test_zero_step_walk():
    result = simulate_quantum_walk(number_of_steps=0)

    assert np.array_equal(result["positions"], [0])
    assert np.allclose(result["final_probabilities"], [1.0])


def test_one_step_distribution():
    result = simulate_quantum_walk(number_of_steps=1)

    assert np.array_equal(result["positions"], [-1, 0, 1])
    assert np.allclose(
        result["final_probabilities"],
        [0.5, 0.0, 0.5],
    )


def test_probability_conservation():
    result = simulate_quantum_walk(number_of_steps=50)

    totals = result["probability_history"].sum(axis=1)

    assert np.allclose(totals, 1.0)


def test_symmetric_distribution():
    result = simulate_quantum_walk(number_of_steps=50)

    probabilities = result["final_probabilities"]

    assert np.allclose(probabilities, probabilities[::-1])


def test_shifted_initial_position():
    result = simulate_quantum_walk(
        number_of_steps=5,
        initial_position=10,
    )

    assert result["positions"][0] == 5
    assert result["positions"][-1] == 15
    assert np.isclose(result["final_probabilities"].sum(), 1.0)


@pytest.mark.parametrize("steps", [-1, 1.5, True])
def test_invalid_number_of_steps(steps):
    with pytest.raises(ValueError):
        simulate_quantum_walk(number_of_steps=steps)


def test_invalid_initial_coin_state():
    with pytest.raises(ValueError):
        simulate_quantum_walk(
            initial_coin_state=[1, 1],
        )
        