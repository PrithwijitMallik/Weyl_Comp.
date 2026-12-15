
import numpy as np
import pytest

from weyl.solver import (
    solve_heat_equation,
    analytical_fourier_solution,
    calculate_rms_error,
)


def test_solution_shapes():
    result = solve_heat_equation(nx=21, ny=21, snapshots=5)
    assert result["X"].shape == (21, 21)
    assert result["Y"].shape == (21, 21)
    assert result["final_frame"].shape == (21, 21)


def test_boundaries_remain_zero():
    result = solve_heat_equation(nx=21, ny=21, snapshots=5)
    frame = result["final_frame"]
    assert np.allclose(frame[0, :], 0)
    assert np.allclose(frame[-1, :], 0)
    assert np.allclose(frame[:, 0], 0)
    assert np.allclose(frame[:, -1], 0)


def test_gaussian_peak_decays():
    result = solve_heat_equation(
        nx=31, ny=31, total_time=0.01, snapshots=5
    )
    initial_peak = np.max(result["snapshots"][0])
    final_peak = np.max(result["final_frame"])
    assert final_peak < initial_peak


def test_solution_is_finite():
    result = solve_heat_equation(nx=21, ny=21, snapshots=5)
    assert np.all(np.isfinite(result["final_frame"]))


def test_stability_condition():
    result = solve_heat_equation(nx=21, ny=21, snapshots=5)
    assert result["stability_number"] <= 0.5


def test_snapshot_times():
    result = solve_heat_equation(nx=21, ny=21, snapshots=5)
    assert len(result["times"]) == 5
    assert result["times"][0] == pytest.approx(0)
    assert result["times"][-1] == pytest.approx(result["total_time"])


def test_fourier_analytical_solution():
    result = solve_heat_equation(
        nx=41,
        ny=41,
        initial_condition="Fourier Mode",
        total_time=0.001,
        snapshots=5,
    )
    analytical = analytical_fourier_solution(
        result["X"],
        result["Y"],
        result["total_time"],
        result["alpha"],
    )
    error = calculate_rms_error(result["final_frame"], analytical)
    assert error < 0.01


def test_rms_error_identical_arrays():
    array = np.array([[1.0, 2.0], [3.0, 4.0]])
    assert calculate_rms_error(array, array) == pytest.approx(0)


def test_rms_error_expected_value():
    numerical = np.array([1.0, 2.0])
    analytical = np.array([2.0, 4.0])
    assert calculate_rms_error(numerical, analytical) == pytest.approx(
        np.sqrt(2.5)
    )


def test_rms_error_shape_mismatch():
    with pytest.raises(ValueError):
        calculate_rms_error(np.zeros((2, 2)), np.zeros((3, 3)))


@pytest.mark.parametrize("nx", [0, 1, 2])
def test_invalid_nx(nx):
    with pytest.raises(ValueError):
        solve_heat_equation(nx=nx)


@pytest.mark.parametrize("ny", [0, 1, 2])
def test_invalid_ny(ny):
    with pytest.raises(ValueError):
        solve_heat_equation(ny=ny)


def test_invalid_alpha():
    with pytest.raises(ValueError):
        solve_heat_equation(alpha=0)


def test_invalid_total_time():
    with pytest.raises(ValueError):
        solve_heat_equation(total_time=0)


def test_invalid_snapshots():
    with pytest.raises(ValueError):
        solve_heat_equation(snapshots=1)


def test_invalid_initial_condition():
    with pytest.raises(ValueError):
        solve_heat_equation(initial_condition="Invalid")
