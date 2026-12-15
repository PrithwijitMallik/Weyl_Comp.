
import numpy as np


def driven_harmonic_oscillator(
    t,
    state,
    mass=1.0,
    spring_constant=4.0,
    damping=0.2,
    force_amplitude=1.0,
    driving_frequency=2.0
):
    """
    Return derivatives for a driven damped harmonic oscillator.

    State:
        state[0] = position
        state[1] = velocity
    """

    if mass <= 0:
        raise ValueError("Mass must be positive.")

    if spring_constant <= 0:
        raise ValueError("Spring constant must be positive.")

    if damping < 0:
        raise ValueError("Damping cannot be negative.")

    if force_amplitude < 0:
        raise ValueError("Force amplitude cannot be negative.")

    if driving_frequency < 0:
        raise ValueError("Driving frequency cannot be negative.")

    position, velocity = state

    driving_force = (
        force_amplitude * np.cos(driving_frequency * t)
    )

    acceleration = (
        driving_force
        - damping * velocity
        - spring_constant * position
    ) / mass

    return np.array([velocity, acceleration])

