"""Exact checks, on small systems, of the variance formula read backwards along the noise.

General form:  Var <O>_t = sum_alpha int_0^t E[ tr( i[V_alpha, O_{t,s}] rhobar_s )^2 ] ds
Free fermions on a weighted graph:
    Var tr(phi X_t) = 2w sum_edges kappa int_0^t E|Y_{t-s}(a,b)|^2 (rho_s(a) - rho_s(b))^2 ds
and on the chain the kernel J_t(x) is 2w E|X_{x,x+1}(t)|^2 for the domain wall.
Both sides are computed from exact matrix exponentials (no sampling).
"""
import numpy as np

rng = np.random.default_rng(7)


def expm(A):
    """Scaling and squaring with a Taylor series."""
    k = max(0, int(np.ceil(np.log2(max(np.abs(A).sum(axis=0).max(), 1e-16)))) + 1)
    B = A / 2.0 ** k
    term = np.eye(len(A), dtype=complex)
    out = term.copy()
    for j in range(1, 19):
        term = term @ B / j
        out = out + term
    for _ in range(k):
        out = out @ out
    return out


def ad(H):
    n = len(H)
    return -1j * (np.kron(H, np.eye(n)) - np.kron(np.eye(n), H.T))


def generators(H0, Vs):
    n = len(H0)
    I = np.eye(n * n)
    L1 = ad(H0).astype(complex)
    L2 = np.kron(ad(H0), I) + np.kron(I, ad(H0))
    for V in Vs:
        A = ad(V)
        L1 = L1 + 0.5 * A @ A
        B = np.kron(A, I) + np.kron(I, A)
        L2 = L2 + 0.5 * B @ B
    return L1, L2


def sides(H0, Vs, rho0, O, t, nodes=14):
    L1, L2 = generators(H0, Vs)
    _, L2h = generators(-H0, Vs)          # Heisenberg picture: the drift changes sign
    x0 = rho0.reshape(-1)
    o = O.T.reshape(-1)                   # tr(O X) = o . vec X
    lhs = np.kron(o, o) @ (expm(t * L2) @ np.kron(x0, x0)) - (o @ (expm(t * L1) @ x0)) ** 2
    xs, wts = np.polynomial.legendre.leggauss(nodes)
    rhs = 0.0
    y0 = O.reshape(-1)
    for x, wt in zip(xs, wts):
        s = 0.5 * t * (x + 1)
        rho = (expm(s * L1) @ x0).reshape(rho0.shape)
        Y2 = expm((t - s) * L2h) @ np.kron(y0, y0)
        for V in Vs:
            g = (1j * (rho @ V - V @ rho)).T.reshape(-1)     # tr(i[V,Y] rho) = g . vec Y
            rhs += 0.5 * t * wt * (np.kron(g, g) @ Y2)
    return lhs.real, rhs.real


def herm(n):
    A = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    return (A + A.conj().T) / 4


def state(n):
    A = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    R = A @ A.conj().T
    return R / np.trace(R)


print("general noisy quantum system, dimension 4, three noises, with a drift Hamiltonian")
for k in range(3):
    l, r = sides(herm(4), [herm(4) for _ in range(3)], state(4), herm(4), t=0.7)
    print(f"  case {k}: left {l:.12f}  right {r:.12f}  difference {abs(l - r):.1e}")


def bound(H0, Vs, rho0, O, t, nodes=14):
    L1, _ = generators(H0, Vs)
    xs, wts = np.polynomial.legendre.leggauss(nodes)
    ev = np.linalg.eigvalsh(O)
    total = 0.0
    for x, wt in zip(xs, wts):
        rho = (expm(0.5 * t * (x + 1) * L1) @ rho0.reshape(-1)).reshape(rho0.shape)
        for V in Vs:
            total += 0.5 * t * wt * np.linalg.svd(V @ rho - rho @ V, compute_uv=False).sum() ** 2
    return (ev[-1] - ev[0]) ** 2 / 4 * total


print("bound from the average state alone: variance / bound (must be at most 1)")
for k in range(4):
    H0, Vs, R, O = herm(4), [herm(4) for _ in range(3)], state(4), herm(4)
    t = 0.7
    l, _ = sides(H0, Vs, R, O, t)
    print(f"  case {k}: {l / bound(H0, Vs, R, O, t):.4f}")


def bond(n, a, b, w):
    E = np.zeros((n, n), complex)
    E[a, b] = 1
    if w == 2:
        return [1j * (E - E.T)]
    return [(E + E.T) / np.sqrt(2), 1j * (E - E.T) / np.sqrt(2)]


print("free fermions on a weighted graph of 5 sites with a cycle and a pendant edge")
edges = [(0, 1, 1.0), (1, 2, 0.4), (2, 0, 1.7), (2, 3, 0.9), (3, 4, 1.3)]
for w in (2, 1):
    n = 5
    Vs = [np.sqrt(k) * V for a, b, k in edges for V in bond(n, a, b, w)]
    f = rng.random(n)
    phi = rng.random(n)
    t = 0.9
    l, r = sides(np.zeros((n, n)), Vs, np.diag(f).astype(complex), np.diag(phi).astype(complex), t)
    L1, L2 = generators(np.zeros((n, n)), Vs)
    xs, wts = np.polynomial.legendre.leggauss(14)
    r2 = 0.0
    for x, wt in zip(xs, wts):
        s = 0.5 * t * (x + 1)
        rho = np.diag((expm(s * L1) @ np.diag(f).reshape(-1)).reshape(n, n)).real
        y = np.diag(phi).reshape(-1)
        Y2 = (expm((t - s) * L2) @ np.kron(y, y)).reshape(n, n, n, n)
        for a, b, k in edges:
            r2 += 0.5 * t * wt * 2 * w * k * Y2[a, b, b, a].real * (rho[a] - rho[b]) ** 2
    print(f"  w={w}: variance {l:.12f}  general form {r:.12f}  edge form {r2:.12f}")

print("chain: J_t(x) from its transform against 2w E|X_{x,x+1}|^2 of a domain wall")
import noisevar as nv

for w in (2, 1):
    sites = np.arange(-23, 25)
    wall = (sites <= 0).astype(float)
    for t, W, _ in nv.moments(wall, [1.0, 4.0], w):
        xs = np.arange(-4, 5)
        J = nv.J_of_x(float(t), xs, w)
        J = np.asarray(J).reshape(len(xs))
        i = [int(np.flatnonzero(sites == x)[0]) for x in xs]
        V = np.array([W[j, j + 1] for j in i])
        print(f"  w={w} t={t:g}: largest difference {np.max(np.abs(J - 2 * w * V)):.1e}, smallest J {J.min():.3e}")
