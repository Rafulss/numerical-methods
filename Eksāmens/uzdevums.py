
import numpy as np
import matplotlib.pyplot as plt

# Parametri
N = 500
r_max = 30
l = 0
sigma = -0.4
tol = 1e-10
max_iter = 10000

# Režģis
r = np.linspace(0, r_max, N + 2)
h = r[1] - r[0]
r_i = r[1:-1]

# 1. Sākuma tuvinājums
u = r_i**(l + 1) * np.exp(-r_i / (l + 1))

# Hamiltona matrica H
d = 1 / h**2 + l * (l + 1) / (2 * r_i**2) - 1 / r_i
a = -1 / (2 * h**2) * np.ones(N - 1)

H = np.diag(d) + np.diag(a, 1) + np.diag(a, -1)

# 2. Izvēlētais parametrs sigma
I = np.eye(N)

# Sākuma normēšana
u = u / np.sqrt(np.sum(u**2) * h)

# Sākuma enerģija
E_old = np.dot(u, H @ u) / np.dot(u, u)

# Inversā iterācija
for i in range(max_iter):

    # 3. Aprēķinām nākamo tuvinājumu
    u_new = np.linalg.solve(H - sigma * I, u)

    # 4. Normējam un aprēķinām enerģiju
    u_new = u_new / np.sqrt(np.sum(u_new**2) * h)

    E_new = np.dot(u_new, H @ u_new) / np.dot(u_new, u_new)

    # 5. Pārbaudām konverģenci
    if abs(E_new - E_old) < tol:
        break

    u = u_new
    E_old = E_new

# Rezultāti
print("Iterāciju skaits:", i + 1)
print("Aprēķinātā enerģija:", E_new)
print("Teorētiskā enerģija:", -1 / (2 * (l + 1)**2))

# Viļņu funkcijas grafiks
plt.plot(r_i, u_new)
plt.xlabel("r")
plt.ylabel("u(r)")
plt.title("Ūdeņraža atoma pamatstāvoklis")
plt.grid()
plt.show()
