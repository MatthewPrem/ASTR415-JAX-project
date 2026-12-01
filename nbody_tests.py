from time import perf_counter

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import nbody
import numpy as np

def test(useJAX, integrator, s, m, t_max = 1, steps = 200, backend = "cpu", plot_name=""):
    energies = np.zeros(steps)
    ts = np.linspace(0, t_max, steps)
    h = t_max / steps
    runTime = 0
    if useJAX:
        try:
            jax.config.update('jax_platform_name', backend)
        except Exception:
            print("Failed to switch to the requested back end")

        ms = jnp.copy(m)

        s = jnp.copy(s)
        tmp = nbody.jax_gravity(s, ts[0], 0.1, ms) # trace and compile
        tmp = nbody.jax_energy(s, ts[0], 0.1, ms) #trace and compile

        t_start = perf_counter()
        for t in ts:
            s = integrator(s, t, h, nbody.jax_gravity, args=(0.1, ms))
            idx = int(steps * t/t_max)
            energies[idx] = nbody.jax_energy(s, t, 0.1, ms)
        t_end = perf_counter()
        runTime = t_end-t_start
    else:
        s = np.copy(s)
        t_start = perf_counter()
        for t in ts:
            s = integrator(s, t, h, nbody.gravity, args=(0.1, m))
            idx = int(steps * t/t_max)
            energies[idx] = nbody.energy(s, t, 0.1, m)
        t_end = perf_counter()
        runTime = t_end - t_start

    fig, ax = plt.subplots()
    ax.plot(ts, energies)
    ax.set_xlabel("time")
    ax.set_ylabel("energy")
    ax.set_title(plot_name)
    fig.savefig(plot_name + ".png", dpi=300)
    return runTime

data = np.loadtxt("initial_conditions.txt")
m = data[:, 0]
pos = data[:, 1:4]
vel = data[:, 4:7]
s = np.empty(6 * len(data))
s[0::2] = pos.flatten()
s[1::2] = vel.flatten()

print(f"Verlet numpy test time: {test(False, nbody.verlet, s, m, plot_name="VerletNP")}")
print(f"Bullfrog numpy {test(False, nbody.bullfrog, s, m, plot_name="BFNP")}")

plt.show()