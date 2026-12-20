import time
import numpy as np
import cupy as cp
import matplotlib.pyplot as plt


def create_hamiltonian(N, xi_max=5.0, dtype=np.float64):
    h = xi_max / N
    xi_inner = np.arange(-N + 1, N) * h

    diagonal = (1.0 / h**2 + xi_inner**2 / 2.0).astype(dtype)
    off_diagonal = np.full(
        len(xi_inner) - 1,
        -1.0 / (2.0 * h**2),
        dtype=dtype
    )

    return (
        np.diag(diagonal)
        + np.diag(off_diagonal, k=1)
        + np.diag(off_diagonal, k=-1)
    )


def synchronize(xp):
    if xp is cp:
        cp.cuda.get_current_stream().synchronize()


def measure_diagonalization(
    H,
    xp,
    minimum_seconds=10.0,
    minimum_repetitions=20
):
    repetitions = 0
    elapsed = 0.0

    synchronize(xp)
    start = time.perf_counter()

    while (
        elapsed < minimum_seconds
        or repetitions < minimum_repetitions
    ):
        xp.linalg.eigh(H)
        synchronize(xp)

        repetitions += 1
        elapsed = time.perf_counter() - start

    return elapsed / repetitions, repetitions


xi_max = 5.0
N_values = np.array([50, 100, 150, 250, 500, 1000])

number_of_measurements = 3
minimum_seconds = 10.0
minimum_repetitions = 20

configurations = [
    ("CPU float32", np, np.float32),
    ("GPU float32", cp, np.float32),
    ("CPU float64", np, np.float64),
    ("GPU float64", cp, np.float64)
]

times = {
    label: np.zeros((len(N_values), number_of_measurements))
    for label, _, _ in configurations
}

print("Mērām vienas diagonalizācijas izpildes laiku.")
print("Matricas izveide un pārsūtīšana nav iekļauta.")

for index, N in enumerate(N_values):
    print(f"\nN = {N}, matricas izmērs = {2*N-1} × {2*N-1}")

    for label, xp, dtype in configurations:
        H_cpu = create_hamiltonian(int(N), xi_max, dtype)
        H = H_cpu if xp is np else cp.asarray(H_cpu)

        xp.linalg.eigh(H)
        synchronize(xp)

        for measurement in range(number_of_measurements):
            average_time, repetitions = measure_diagonalization(
                H,
                xp,
                minimum_seconds,
                minimum_repetitions
            )

            times[label][index, measurement] = average_time

            print(
                f"{label}, mērījums {measurement + 1}: "
                f"{average_time:.6f} s, "
                f"atkārtojumi: {repetitions}"
            )

        del H, H_cpu

median_times = {
    label: np.median(measurements, axis=1)
    for label, measurements in times.items()
}

print("\nVienas diagonalizācijas laika mediāna")
print(
    f"{'N':<6} {'M':<7} "
    f"{'CPU float32':>13} {'GPU float32':>13} "
    f"{'CPU float64':>13} {'GPU float64':>13}"
)

for index, N in enumerate(N_values):
    values = " ".join(
        f"{median_times[label][index]:13.6f}"
        for label, _, _ in configurations
    )
    print(f"{N:<6} {2*N-1:<7} {values}")

print("\nPaātrinājums: CPU laiks / GPU laiks")
print(f"{'N':<6} {'float32':>12} {'float64':>12}")

for index, N in enumerate(N_values):
    speedup32 = (
        median_times["CPU float32"][index]
        / median_times["GPU float32"][index]
    )
    speedup64 = (
        median_times["CPU float64"][index]
        / median_times["GPU float64"][index]
    )

    print(f"{N:<6} {speedup32:12.2f} {speedup64:12.2f}")

styles = {
    "CPU float32": ("tab:blue", "o"),
    "GPU float32": ("tab:orange", "o"),
    "CPU float64": ("tab:green", "s"),
    "GPU float64": ("tab:red", "s")
}

fig1, ax1 = plt.subplots(figsize=(8, 5))

for label, _, _ in configurations:
    color, marker = styles[label]
    ax1.plot(
        N_values,
        median_times[label],
        color=color,
        marker=marker,
        linestyle="-",
        label=label
    )

ax1.set_xlabel(r"$N$")
ax1.set_ylabel("Vienas diagonalizācijas laiks (s; lin)")
ax1.grid()
ax1.legend()

fig1.tight_layout()

fig2, ax2 = plt.subplots(figsize=(8, 5))

for label, _, _ in configurations:
    color, marker = styles[label]
    ax2.loglog(
        N_values,
        median_times[label],
        color=color,
        marker=marker,
        linestyle="-",
        label=label
    )

ax2.set_xlabel(r"$N$")
ax2.set_ylabel("Vienas diagonalizācijas laiks (s; log)")
ax2.grid()
ax2.legend()

fig2.tight_layout()

plt.show()