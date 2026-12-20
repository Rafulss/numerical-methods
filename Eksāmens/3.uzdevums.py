import numpy as np
import matplotlib.pyplot as plt

# Parametri
N = 1000
r_max = 40
tol = 1e-10
max_iter = 10000

# Režģis
r = np.linspace(0, r_max, N + 2)
h = r[1] - r[0]
r_i = r[1:-1]
I = np.eye(N)

# Kvantu skaitļa l vērtības
l_vertibas = [0, 1, 2]
E_aprekinata = []
E_teoretiska = []
u_funkcijas = []

for l in l_vertibas:
    # Teorētiskā mazākā īpašvērtība un parametrs sigma
    E_teor = -1 / (2 * (l + 1)**2)
    sigma = 0.9 * E_teor

    # 1. Sākuma tuvinājums
    u = r_i**(l + 1) * np.exp(-r_i / (l + 1))
    u = u / np.sqrt(np.sum(u**2) * h)

    # Hamiltona matrica ar 3-punktu galīgo diferenču formulu
    d = 1 / h**2 + l * (l + 1) / (2 * r_i**2) - 1 / r_i
    a = -1 / (2 * h**2) * np.ones(N - 1)
    H = np.diag(d) + np.diag(a, 1) + np.diag(a, -1)

    # 2. Izvēlamies sigma un sagatavojam matricu
    A = H - sigma * I

    # Sākuma enerģija
    E_veca = np.dot(u, H @ u) / np.dot(u, u)

    # 3.-5. Inversā iterācija, normēšana un konverģences pārbaude
    for i in range(max_iter):
        u_jauns = np.linalg.solve(A, u)
        u_jauns = u_jauns / np.sqrt(np.sum(u_jauns**2) * h)

        E_jauna = np.dot(u_jauns, H @ u_jauns) / np.dot(u_jauns, u_jauns)
        starpiba = abs(E_jauna - E_veca)

        u = u_jauns
        E_veca = E_jauna

        if starpiba < tol:
            break
    else:
        print("Brīdinājums: iterācija nesasniedza precizitāti, l =", l)

    E_aprekinata.append(E_jauna)
    E_teoretiska.append(E_teor)
    u_funkcijas.append(u.copy())

    print("l =", l)
    print("Iterāciju skaits:", i + 1)
    print("Aprēķinātā īpašvērtība:", E_jauna)
    print("Teorētiskā īpašvērtība:", E_teor)
    print("Absolūtā kļūda:", abs(E_jauna - E_teor))
    print()

# Aprēķināto un teorētisko īpašvērtību salīdzinājums
plt.plot(l_vertibas, E_aprekinata, "o-", label="Aprēķinātā")
plt.plot(l_vertibas, E_teoretiska, "s--", label="Teorētiskā")
plt.xlabel("l")
plt.ylabel("Enerģija E")
plt.title("Ūdeņraža atoma mazākās īpašvērtības")
plt.xticks(l_vertibas)
plt.grid()
plt.legend()
plt.show()
