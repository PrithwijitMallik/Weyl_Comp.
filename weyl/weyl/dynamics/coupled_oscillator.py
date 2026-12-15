import numpy as np

def coupled_harmonic_oscillators(
        t,
        state,
        mass=1.0,
        spring_constant=4.0
):
     """
    Two equal masses connected by three identical springs.

    State:
        state[0] = position of mass 1
        state[1] = velocity of mass 1
        state[2] = position of mass 2
        state[3] = velocity of mass 2
    """
     if mass <=0:
          raise ValueError("Mass must be positive.")
     if spring_constant <=0:
          raise ValueError("Spring constant must be positive.")
     x1, v1, x2, v2= state
     a1=(-2*spring_constant*x1 + spring_constant*x2)/mass
     a2=(spring_constant*x1 -2* spring_constant*x2)/mass
     return np.array([v1,a1,v2,a2])