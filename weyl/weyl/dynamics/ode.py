
import numpy as np

def euler_ode(function, initial_state, time_points):
    """Solve an ODE system using the forward Euler method."""

    time_points = np.asarray(time_points, dtype=float)
    initial_state = np.asarray(initial_state, dtype=float)

    if time_points.ndim != 1 or len(time_points) < 2:
        raise ValueError("At least two time points are required.")

    if not np.all(np.isfinite(time_points)):
        raise ValueError("Time points must be finite.")

    if np.any(np.diff(time_points) <= 0):
        raise ValueError("Time points must be strictly increasing.")

    if initial_state.ndim != 1 or initial_state.size == 0:
        raise ValueError("Initial state must be a non-empty 1D array.")

    if not np.all(np.isfinite(initial_state)):
        raise ValueError("Initial state must contain finite values.")

    solution = np.zeros((len(time_points), len(initial_state)))
    solution[0] = initial_state

    for i in range(len(time_points) - 1):
        t = time_points[i]
        h = time_points[i + 1] - time_points[i]
        y = solution[i]

        derivative = np.asarray(function(t, y), dtype=float)

        if derivative.shape != initial_state.shape:
            raise ValueError("Derivative shape must match initial state.")

        if not np.all(np.isfinite(derivative)):
            raise ValueError("Derivative must contain finite values.")

        solution[i + 1] = y + h * derivative

    return solution


def harmonic_oscillator(t, state, mass=1.0, spring_constant=4.0):
    """Describe a one-dimensional spring-mass harmonic oscillator."""

    if mass <= 0 or spring_constant <= 0:
        raise ValueError("Mass and spring constant must be positive.")

    position, velocity = state
    acceleration = -(spring_constant / mass) * position

    return np.array([velocity, acceleration])


def rk4_ode(function, initial_state, time_points):
    """Solve an ODE system using the fourth-order Runge-Kutta method."""

    time_points = np.asarray(time_points, dtype=float)
    initial_state = np.asarray(initial_state, dtype=float)

    if time_points.ndim != 1 or len(time_points) < 2:
        raise ValueError("At least two time points are required.")

    if not np.all(np.isfinite(time_points)):
        raise ValueError("Time points must be finite.")

    if np.any(np.diff(time_points) <= 0):
        raise ValueError("Time points must be strictly increasing.")

    if initial_state.ndim != 1 or initial_state.size == 0:
        raise ValueError("Initial state must be a non-empty 1D array.")

    if not np.all(np.isfinite(initial_state)):
        raise ValueError("Initial state must contain finite values.")

    solution = np.zeros((len(time_points), len(initial_state)))
    solution[0] = initial_state

    for i in range(len(time_points) - 1):
        t = time_points[i]
        h = time_points[i + 1] - time_points[i]
        y = solution[i]

        k1 = np.asarray(function(t, y), dtype=float)
        k2 = np.asarray(function(t + h / 2, y + h * k1 / 2), dtype=float)
        k3 = np.asarray(function(t + h / 2, y + h * k2 / 2), dtype=float)
        k4 = np.asarray(function(t + h, y + h * k3), dtype=float)

        if any(k.shape != initial_state.shape for k in (k1, k2, k3, k4)):
            raise ValueError("Derivative shape must match initial state.")

        if not all(np.all(np.isfinite(k)) for k in (k1, k2, k3, k4)):
            raise ValueError("Derivative must contain finite values.")

        solution[i + 1] = y + (h / 6) * (
            k1 + 2 * k2 + 2 * k3 + k4
        )

    return solution

def rk4_ode(function, initial_state, time_points):
    """
    Solve a system of ordinary differential equations
    using the fourth-order Runge-Kutta method.
    """

    time_points = np.asarray(time_points, dtype=float)
    initial_state = np.asarray(initial_state, dtype=float)

    if time_points.ndim != 1 or len(time_points) < 2:
        raise ValueError("At least two time points are required.")

    if not np.all(np.isfinite(time_points)):
        raise ValueError("Time points must be finite.")

    if np.any(np.diff(time_points) <= 0):
        raise ValueError("Time points must be strictly increasing.")

    if initial_state.ndim != 1 or initial_state.size == 0:
        raise ValueError("Initial state must be a non-empty 1D array.")

    if not np.all(np.isfinite(initial_state)):
        raise ValueError("Initial state must contain finite values.")

    solution = np.zeros(
        (len(time_points), len(initial_state)),
        dtype=float
    )

    solution[0] = initial_state

    for i in range(len(time_points) - 1):
        t = time_points[i]
        h = time_points[i + 1] - time_points[i]
        y = solution[i]

        k1 = np.asarray(function(t, y), dtype=float)
        k2 = np.asarray(function(t + h / 2, y + h * k1 / 2), dtype=float)
        k3 = np.asarray(function(t + h / 2, y + h * k2 / 2), dtype=float)
        k4 = np.asarray(function(t + h, y + h * k3), dtype=float)

        if any(k.shape != initial_state.shape for k in (k1, k2, k3, k4)):
            raise ValueError("Derivative shape must match initial state.")

        if not all(np.all(np.isfinite(k)) for k in (k1, k2, k3, k4)):
            raise ValueError("Derivative must contain finite values.")

        solution[i + 1] = y + (h / 6) * (
            k1 + 2 * k2 + 2 * k3 + k4
        )

    return solution

def damped_harmonic_oscillator(
        t,
        state,
        mass=1.00,
        spring_constant=4.0,
        damping=0.2
    ):
    """
    Return the derivatives for a damped harmonic oscillator.

    State:
        state[0] = position
        state[1] = velocity
    """
    if mass <=0:
        raise ValueError("Mass must be positive.")
    if spring_constant<=0:
        raise  ValueError("Spring consant must be positive.")
    if damping<0:
        raise ValueError("Damping cannot be negative.")
    position, velocity = state

    acceleration = (
        -damping*velocity - spring_constant*position
    )/ mass

    return np.array([velocity,acceleration])

