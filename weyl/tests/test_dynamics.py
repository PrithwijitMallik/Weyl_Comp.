
import numpy as np
import pytest

from weyl.dynamics.ode import (
    euler_ode,
    rk4_ode,
    harmonic_oscillator,
)


def test_euler_output_shape():
    """Euler should return one state for every time point."""

    time_points = np.linspace(0, 10, 101)

    solution = euler_ode(
        harmonic_oscillator,
        [1.0, 0.0],
        time_points
    )

    assert solution.shape == (101, 2)


def test_rk4_output_shape():
    """RK4 should return one state for every time point."""

    time_points = np.linspace(0, 10, 101)

    solution = rk4_ode(
        harmonic_oscillator,
        [1.0, 0.0],
        time_points
    )

    assert solution.shape == (101, 2)


def test_rk4_is_more_accurate_than_euler():
    """RK4 should be more accurate for this oscillator test."""

    time_points = np.linspace(0, 10, 1001)

    euler_solution = euler_ode(
        harmonic_oscillator,
        [1.0, 0.0],
        time_points
    )

    rk4_solution = rk4_ode(
        harmonic_oscillator,
        [1.0, 0.0],
        time_points
    )

    exact_position = np.cos(2 * time_points)
    exact_velocity = -2 * np.sin(2 * time_points)

    euler_position_error = np.sqrt(
        np.mean((euler_solution[:, 0] - exact_position) ** 2)
    )

    rk4_position_error = np.sqrt(
        np.mean((rk4_solution[:, 0] - exact_position) ** 2)
    )

    assert rk4_position_error < euler_position_error


def test_rk4_preserves_oscillator_energy():
    from weyl.dynamics.visualization import calculate_oscillator_energy

    time_points = np.linspace(0, 10, 1001)

    solution = rk4_ode(
        harmonic_oscillator,
        [1.0, 0.0],
        time_points
    )

    energy = calculate_oscillator_energy(solution)

    assert np.max(np.abs(energy - energy[0])) < 1e-7

def test_relative_energy_error_starts_at_zero():
        from weyl.dynamics.visualization import calculate_relative_energy_error

        energy = np.array([2.0,2.1,1.9,2.05])
        error= calculate_relative_energy_error(energy)

        assert error[0]==0.0 

def test_relative_energy_error_rejects_zero_initial_energy():
    from weyl.dynamics.visualization import calculate_oscillator_energy

    energy = np.array([0.0,1.0,2.0])
    with pytest.raises(ValueError):
        calculate_oscillator_energy(energy)

def test_damped_oscillator_energy_decreases():
    from weyl.dynamics.ode import damped_harmonic_oscillator
    from weyl.dynamics.visualization import (
        calculate_damped_oscillator_energy
    )

    time_points = np.linspace(0, 20, 2001)

    solution = rk4_ode(
        damped_harmonic_oscillator,
        [1.0, 0.0],
        time_points
    )

    energy = calculate_damped_oscillator_energy(solution)

    assert energy[-1] < energy[0]

def test_coupled_oscillator_conserves_energy():
    from weyl.dynamics.coupled_oscillator import (
        coupled_harmonic_oscillators
    )
    from weyl.dynamics.visualization import (
        calculate_coupled_oscillator_energy
    )

    time_points = np.linspace(0, 20, 2001)

    solution = rk4_ode(
        coupled_harmonic_oscillators,
        [1.0, 0.0, 0.0, 0.0],
        time_points
    )

    energy = calculate_coupled_oscillator_energy(solution)

    relative_energy_drift = (
        np.max(np.abs(energy - energy[0])) / abs(energy[0])
    )

    assert relative_energy_drift < 1e-6

def test_coupled_oscillator_energy_has_correct_initial_value():
    from weyl.dynamics.visualization import (
        calculate_coupled_oscillator_energy
    )

    solution = np.array([[1.0, 0.0, 0.0, 0.0]])

    energy = calculate_coupled_oscillator_energy(solution)

    assert energy[0] == pytest.approx(4.0)


def test_coupled_oscillator_energy_is_finite():
    from weyl.dynamics.visualization import (
        calculate_coupled_oscillator_energy
    )

    solution = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.5, 1.0, -0.5, -1.0],
        [0.0, 0.0, 0.0, 0.0]
    ])

    energy = calculate_coupled_oscillator_energy(solution)

    assert np.all(np.isfinite(energy))
    assert np.all(energy >= 0)

def test_driven_oscillator_initial_acceleration():
    from weyl.dynamics.driven_oscillator import driven_harmonic_oscillator

    result= driven_harmonic_oscillator(
    0.0, [0.0,0.0]
    )
    assert result[0]==0.0
    assert result [1]==1.0
def test_driven_oscillator_zero_force_produces_no_motion():
    from weyl.dynamics.driven_oscillator import driven_harmonic_oscillator

    time_points = np.linspace(0, 10, 1001)

    solution = rk4_ode(
        lambda time, state: driven_harmonic_oscillator(
            time,
            state,
            force_amplitude=0.0
        ),
        [0.0, 0.0],
        time_points
    )

    assert np.allclose(solution, 0.0)
def test_driven_oscillator_rejects_negative_damping():
    from weyl.dynamics.driven_oscillator import driven_harmonic_oscillator

    import pytest

    with pytest.raises(ValueError):
        driven_harmonic_oscillator(
            0.0,
            [0.0, 0.0],
            damping=-0.1
        )
def test_driven_oscillator_solution_is_finite():
    from weyl.dynamics.driven_oscillator import driven_harmonic_oscillator

    time_points = np.linspace(0, 30, 3001)

    solution = rk4_ode(
        driven_harmonic_oscillator,
        [0.0, 0.0],
        time_points
    )

    assert np.all(np.isfinite(solution))
def test_driven_oscillator_resonance_peak():
    from weyl.dynamics.driven_oscillator import (
        driven_harmonic_oscillator
    )
    from weyl.dynamics.ode import rk4_ode

    time_points = np.linspace(0, 60, 6001)
    frequencies = [1.8, 2.0, 2.2]
    amplitudes = []

    for frequency in frequencies:
        solution = rk4_ode(
            lambda time, state: driven_harmonic_oscillator(
                time,
                state,
                driving_frequency=frequency
            ),
            [0.0, 0.0],
            time_points
        )

        amplitude = np.max(np.abs(solution[4000:, 0]))
        amplitudes.append(amplitude)

    assert amplitudes[1] > amplitudes[0]
    assert amplitudes[1] > amplitudes[2]