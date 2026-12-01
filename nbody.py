import jax
import jax.numpy as jnp
import numpy as np
import os

os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"


def gravity(s, t, eps2, m):
    """
    Returns N-body equation derivatives in a form suitable for integration.
    This is a direct, brute-force method that scales quadratically.
    We are using a fast NumPy approach, but with the reqirement for nonzero
    softening

    Parameters
    ----------
    s : ndarray of floats
        State vector with ordering x0, vx0, y0, vy0, z0, vz0, x1, vx1, ...
        x, y, z are position components; vx, vy, vz are velocity components.
        The array has shape (6*N,), where N is the number of particles.
    t : float
        Time (independent variable, not used but passed from integrator).
    eps2 : float
        Square of softening parameter (must be greater than be zero).
    m : ndarray of floats
        Particle masses.
        The array has shape (N,), where N is the number of particles.

    Returns
    -------
    d : ndarray of floats.
        Derivatives vector, ordering vx0, ax0, vy0, ay0, vz0, az0, vx1, ...
        vx, vy, vz: velocity components; ax, ay, az: acceleration components.
        The array has shape (6*N,), where N is the number of particles.

    """
    N = len(m)
    pos = s[0::2].reshape(N, 3)  # extract positions as vectors
    acc = np.zeros_like(pos)
    for i in range(N):
        rs = pos[i] - pos
        r2 = (rs**2).sum(axis=1) + eps2
        ir3 = -m / (np.sqrt(r2) * r2)
        acc[i] = (ir3[:, np.newaxis] * rs).sum(axis=0)
    # need to splice everything back into the correct order
    # (vx0, ax0, vy0, ay0, vz0, az0, vx1, ax1, ...)...
    d = np.empty(6 * N)
    d[0::2] = s[1::2]  # velocity components
    d[1::2] = acc.flatten()  # acceleration components
    return d


@jax.jit
def jax_gravity(s, t, eps2, m):
    """
    Same as the gravity function, but using jax device primitives and jit
    compilation.

    Parameters
    ----------
    s : ndarray of floats
        State vector with ordering x0, vx0, y0, vy0, z0, vz0, x1, vx1, ...
        x, y, z are position components; vx, vy, vz are velocity components.
        The array has shape (6*N,), where N is the number of particles.
    t : float
        Time (independent variable, not used but passed from integrator).
    eps2 : float
        Square of softening parameter (must be greater than be zero).
    m : ndarray of floats
        Particle masses.
        The array has shape (N,), where N is the number of particles.

    Returns
    -------
    d : ndarray of floats.
        Derivatives vector, ordering vx0, ax0, vy0, ay0, vz0, az0, vx1, ...
        vx, vy, vz: velocity components; ax, ay, az: acceleration components.
        The array has shape (6*N,), where N is the number of particles.


    """
    N = len(m)
    pos = s[0::2].reshape(N, 3)  # extract positions
    vel = s[1::2]                # extract velocities
    
    # Vectorized pairwise separation: shape (N, N, 3)
    rs = pos[:, jnp.newaxis, :] - pos[jnp.newaxis, :, :]
    
    # Pairwise squared distances: shape (N, N)
    r2 = jnp.sum(rs**2, axis=-1) + eps2
    
    # Acceleration matrix: shape (N, N, 1)
    ir3 = -m[jnp.newaxis, :, jnp.newaxis] / (jnp.sqrt(r2) * r2)[:, :, jnp.newaxis]
    
    # Sum over all interacting particles to get shape (N, 3)
    acc = jnp.sum(ir3 * rs, axis=1)
    
    # Interleave velocities and accelerations into (6*N,)
    d = jnp.empty(6 * N)
    d = d.at[0::2].set(vel)
    d = d.at[1::2].set(acc.flatten())
    return d

    # N = len(m)
    # pos = s[0::2].reshape(N, 3)  # extract positions as vectors
    # acc = jnp.zeros_like(pos)
    # for i in range(N):
    #     rs = pos[i] - pos
    #     r2 = (rs**2).sum(axis=1) + eps2
    #     ir3 = -m / (jnp.sqrt(r2) * r2)
    #     acc = acc.at[i].set((ir3[:, jnp.newaxis] * rs).sum(axis=0))
    # # need to splice everything back into the correct order
    # # (vx0, ax0, vy0, ay0, vz0, az0, vx1, ax1, ...)...
    # d = jnp.empty(6 * N)
    # d = d.at[0::2].set(s[1::2])  # velocity components
    # d = d.at[1::2].set(acc.flatten())  # acceleration components
    # return d


def energy(s, t, eps2, m):
    """
    Returns total energy of system. The potential energy calculation follows
    the same fast NumPy approach used in gravity().

    Parameters
    ----------
    See gravity() above.

    Returns
    -------
    total energy : float
        Sum kinetic and potential energy of all particles in the system.
    """
    N = len(m)
    pos = s[0::2].reshape(N, 3)
    vel = s[1::2].reshape(N, 3)
    
    ke = 0.5 * (m[:, jnp.newaxis] * (vel**2)).sum()
    
    # Vectorized pairwise potential energy calculation
    rs = pos[:, jnp.newaxis, :] - pos[jnp.newaxis, :, :]
    r2 = jnp.sum(rs**2, axis=-1) + eps2
    
    # Avoid dividing by eps2 self-interaction if you prefer, 
    # but since it's a fixed softening parameter, we can just calculate pairwise 
    pei = -m[jnp.newaxis, :] / jnp.sqrt(r2)
    
    # m[i] * pei.sum() over all particles
    pe = jnp.sum(m[:, jnp.newaxis] * pei)
    pe /= 2  # adjust for double counting
    return ke + pe
    # N = len(m)
    # pos = s[0::2].reshape(N, 3)
    # vel = s[1::2].reshape(N, 3)
    # ke = 0.5 * (m[:, np.newaxis] * (vel**2)).sum()
    # pe = 0.0
    # for i in range(N):
    #     rs = pos[i] - pos
    #     r2 = (rs**2).sum(axis=1) + eps2
    #     pei = -np.divide(
    #         m * np.ones_like(r2),
    #         np.sqrt(r2),
    #         out=np.zeros_like(r2),
    #         where=r2 != eps2,
    #     )
    #     pe += m[i] * pei.sum()
    # pe /= 2  # adjust for double counting
    # return ke + pe


def jax_energy(s, t, eps2, m):
    """
    Same as the energy function, but using jax device primitives and jit
    compilation.

    Parameters
    ----------
    See gravity() above.

    Returns
    -------
    total energy : float
        Sum kinetic and potential energy of all particles in the system.
    """
    N = len(m)
    pos = s[0::2].reshape(N, 3)
    vel = s[1::2].reshape(N, 3)
    ke = 0.5 * (m[:, jnp.newaxis] * (vel**2)).sum()
    pe = 0.0
    for i in range(N):
        rs = pos[i] - pos
        r2 = (rs**2).sum(axis=1) + eps2
        pei = -jnp.divide(
            m * jnp.ones_like(r2),
            jnp.sqrt(r2)
        )
        pe += m[i] * pei.sum()
    pe /= 2  # adjust for double counting
    return ke + pe


def verlet(s, t, h, deriv, args):
    """
    Verlet/leapfrog integration scheme (symplectic)
    Note that this function assumes that the velocities are
    a half time-step ahead of the positions.

    Parameters
    ----------
    s : ndarray of floats
        State vector with ordering x0, vx0, y0, vy0, z0, vz0, x1, vx1, ...
        x, y, z are position components; vx, vy, vz are velocity components.
        The array has shape (6*N,), where N is the number of particles.
    t : float
        Time (independent variable, not used but passed from integrator).
    h : float
        Time step.
    deriv : function pointer
        A pointer to a function that calculates the derivatives of each state
        at the current state and time.
    *args : tuple
        A tuple that contians any additional arguments to be passed to
        the deriv function
    """
    N = len(s) // 6
    pos = s[0::2]
    vel = s[1::2]
    posnew = pos + h * vel
    d = np.copy(s)  # inefficient
    d[0::2] = posnew
    k = h * deriv(d, t + h, *args)
    velnew = vel + k[1::2]
    d[1::2] = velnew
    return d

def jax_verlet(s, t, h, deriv, args):
    """
    Verlet/leapfrog integration scheme (symplectic)
    Note that this function assumes that the velocities are
    a half time-step ahead of the positions.

    Parameters
    ----------
    s : ndarray of floats
        State vector with ordering x0, vx0, y0, vy0, z0, vz0, x1, vx1, ...
        x, y, z are position components; vx, vy, vz are velocity components.
        The array has shape (6*N,), where N is the number of particles.
    t : float
        Time (independent variable, not used but passed from integrator).
    h : float
        Time step.
    deriv : function pointer
        A pointer to a function that calculates the derivatives of each state
        at the current state and time.
    *args : tuple
        A tuple that contians any additional arguments to be passed to
        the deriv function
    """
    pos = s[0::2]
    vel = s[1::2]
    posnew = pos + h * vel
    d = s.at[0::2].set(posnew)  # inefficient
    k = h * deriv(d, t + h, *args)
    velnew = vel + k[1::2]
    d = d.at[1::2].set(velnew)
    return d


def bullfrog(s, D, h, deriv, args):
    """
    Simple bullfrog integration scheme (non-symplectic)
    Note that time is given in scale factor time rather than true universe time.

    Parameters
    ----------
    s : ndarray of floats
        State vector with ordering x0, vx0, y0, vy0, z0, vz0, x1, vx1, ...
        x, y, z are position components; vx, vy, vz are velocity components.
        The array has shape (6*N,), where N is the number of particles.
    D : float
        Scale factor time (independent variable, used to calculate frame number).
    h : float
        Time step in scale factor time.
    deriv : function pointer
        A pointer to a function that calculates the derivatives of each state
        at the current state and time.
    *args : tuple
        A tuple that contians any additional arguments to be passed to
        the deriv function
    """
    N = len(s) // 6
    pos = s[0::2]
    vel = s[1::2]
    pos_half = pos + h / 2 * vel
    frame = D / h
    alpha = (4 * frame * (4 * frame + 1) - 5) / (
        4 * frame * (4 * frame + 7) + 7
    )
    beta = 1 - alpha
    inv_D_half = 1 / ((frame + 0.5) * h)
    d = np.copy(s)  # inefficient

    velnew = alpha * vel + beta * inv_D_half * deriv(d, D + h, *args)[1::2]
    posnew = pos_half + h / 2 * velnew
    d[0::2] = posnew
    k = h * deriv(d, D + h, *args)
    velnew = vel + k[1::2]
    d[1::2] = velnew
    return d