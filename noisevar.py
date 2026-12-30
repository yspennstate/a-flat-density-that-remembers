"""Free fermions with noisy hopping on a chain: the variance over the noise of the number of particles beyond r.

w = 2: real noise (every bond rotates its two orbitals by a Brownian angle, E dB^2 = dt).
w = 1: complex noise (H dt = e_{a,a+1} dZ + h.c., E|dZ|^2 = dt).

Three independent ways to the same number:
  identity(f, r, t, w)     int_0^t sum_a J_{t-s}(a-r) (rho_a(s) - rho_{a+1}(s))^2 ds          (the theorem)
  moments(f, times, w)     the closed second moment equations on a chain of len(f) sites     (no theorem used)
  sample(f, t, w, ...)     noise realisations of the circuit                                   (no equations used)
"""
import math

import numpy as np


# --------------------------------------------------------------------------------------------- the universal kernel
def _talbot_nodes(t, M):
    rr = 2 * M / (5 * t)
    th = np.arange(1, M) * math.pi / M
    cot = 1 / np.tan(th)
    z = rr * th * (cot + 1j)
    weights = (rr / M) * np.exp(z * t) * (1 + 1j * (th + (th * cot - 1) * cot))
    return np.concatenate(([rr], z)), np.concatenate(([0.5 * rr / M * math.exp(rr * t)], weights))


def small_root(z, c):
    """The root of z + 4 = 2c (zeta + 1/zeta) inside the unit disc."""
    u = z + 4
    return 4 * c / (u + np.sqrt(u - 4 * c) * np.sqrt(u + 4 * c))


def q_poly(x, c, w):
    return c + w * x - (2 * w + 1) * c * x * x + w * x ** 3


def J_hat(z, c, w):
    x = small_root(z, c)
    return w * x * x / (2 * (c - x) * q_poly(x, c, w))


def wave_numbers(n=1024):
    """Midpoints of (0, pi): the integrands are even in k and periodic."""
    return (np.arange(n) + 0.5) * math.pi / n


def J_of_k(t, k, w, M=32):
    """J_t(k) for one time t > 0 and an array of wave numbers, by numerical Laplace inversion."""
    z, weights = _talbot_nodes(t, M)
    values = J_hat(z[:, None], np.cos(k / 2)[None, :], w)
    return (weights[:, None] * values).sum(axis=0).real


def J_of_x(t, x, w, k=None, M=32):
    """J_t(x) for one time and an array of integer displacements x."""
    k = wave_numbers() if k is None else k
    return np.cos(np.outer(np.atleast_1d(x), k)) @ J_of_k(t, k, w, M) / len(k)


def h_of_x(t, x, k=None):
    """The walk that jumps at rate 1/2 to each side: h_t(k) = exp(-(1 - cos k) t)."""
    k = wave_numbers() if k is None else k
    return np.cos(np.outer(np.atleast_1d(x), k)) @ np.exp(-(1 - np.cos(k)) * t) / len(k)


# --------------------------------------------------------------------------------------------- mean density
def heat_modes(n):
    lap = -2 * np.eye(n) + np.eye(n, k=1) + np.eye(n, k=-1)
    lap[0, 0] = lap[-1, -1] = -1
    return np.linalg.eigh(lap)


def density(f, s):
    """rho(s) for an array of times s, shape (len(f), len(s))."""
    vals, vecs = heat_modes(len(f))
    return vecs @ (np.exp(np.outer(vals, s)) * (vecs.T @ f)[:, None])


def time_grid(t, n=160):
    """Nodes and weights on (0, t), crowded near 0 where a sharp start has large gradients (s = t u^3)."""
    u, du = np.polynomial.legendre.leggauss(n)
    u, du = (u + 1) / 2, du / 2
    return t * u ** 3, 3 * t * u ** 2 * du


def bond_positions(sites):
    """Bond (a, a+1) carries the label a."""
    return sites[:-1]


def identity(f, sites, r, t, w, nk=1024, ns=160):
    """The theorem, for the chain `sites` (consecutive integers) far longer than sqrt(t) on both sides of r."""
    s, ds = time_grid(t, ns)
    rho = density(f, s)
    q = (rho[1:] - rho[:-1]) ** 2                           # bonds x times
    k = wave_numbers(nk)
    cos = np.cos(np.outer(bond_positions(sites) - r, k))    # bonds x k
    q_k = cos.T @ q                                         # k x times   (only the even part enters)
    total = 0.0
    for j in range(len(s)):
        total += ds[j] * float(J_of_k(t - s[j], k, w) @ q_k[:, j]) / nk
    return total


def hydrodynamic(f, sites, r, t, w, nk=1024, ns=160):
    """(w/2) int sum h_{t-s}(a-r) q_a(s) ds, the long time form."""
    s, ds = time_grid(t, ns)
    rho = density(f, s)
    q = (rho[1:] - rho[:-1]) ** 2
    k = wave_numbers(nk)
    cos = np.cos(np.outer(bond_positions(sites) - r, k))
    q_k = cos.T @ q
    h = np.exp(-np.outer(1 - np.cos(k), t - s))
    return (w / 2) * float(np.sum(h * q_k * ds[None, :])) / nk


# --------------------------------------------------------------------------------------------- moment equations
def _rates(W, P, w):
    """d/dt of W_mn = E|X_mn|^2 and of P_mn = E det of the {m, n} minor."""
    def walk(A):
        out = -4 * A
        out[1:] += A[:-1]
        out[:-1] += A[1:]
        out[:, 1:] += A[:, :-1]
        out[:, :-1] += A[:, 1:]
        out[0] += A[0]
        out[-1] += A[-1]
        out[:, 0] += A[:, 0]
        out[:, -1] += A[:, -1]
        return out

    n = len(W)
    a = np.arange(n - 1)
    dW, dP = walk(W), walk(P)
    on_bond = 2 * w * W[a, a + 1] + 2 * P[a, a + 1]
    dW[a, a] += on_bond
    dW[a + 1, a + 1] += on_bond
    dW[a, a + 1] -= on_bond
    dW[a + 1, a] -= on_bond
    dP[a, a + 1] += 2 * P[a, a + 1]                        # exclusion: no jump onto the other particle
    dP[a + 1, a] += 2 * P[a + 1, a]
    np.fill_diagonal(dP, 0)
    return dW, dP


def moments(f, times, w, h=0.05):
    """Yield (t, W, P) at the increasing times given, by fourth order Runge-Kutta."""
    W = np.diag(f.astype(float) ** 2)
    P = np.outer(f, f).astype(float)
    np.fill_diagonal(P, 0)
    now = 0.0
    for t in times:
        steps = max(1, int(math.ceil((t - now) / h - 1e-9)))
        d = (t - now) / steps
        for _ in range(steps if t > now else 0):
            a1, b1 = _rates(W, P, w)
            a2, b2 = _rates(W + d / 2 * a1, P + d / 2 * b1, w)
            a3, b3 = _rates(W + d / 2 * a2, P + d / 2 * b2, w)
            a4, b4 = _rates(W + d * a3, P + d * b3, w)
            W = W + d / 6 * (a1 + 2 * a2 + 2 * a3 + a4)
            P = P + d / 6 * (b1 + 2 * b2 + 2 * b3 + b4)
        now = t
        yield t, W, P


def covariance(W, P, rho):
    """E[X_mm X_nn] - rho_m rho_n = W_mn + P_mn - rho rho off the diagonal, W_mm - rho_m^2 on it."""
    C = W + P - np.outer(rho, rho)
    C[np.diag_indices_from(C)] = np.diag(W) - rho ** 2
    return C


def noise_variance(f, sites, r, times, w, h=0.05):
    out = []
    tail = (sites > r).astype(float)
    for t, W, P in moments(f, times, w, h):
        rho = density(f, [t])[:, 0]
        out.append(float(tail @ covariance(W, P, rho) @ tail))
    return out


# --------------------------------------------------------------------------------------------- noise realisations
def sample(f, t, w, runs, dt=0.02, seed=1, record=None):
    """Densities X_aa of `runs` realisations at time t, shape (runs, len(f)); f must be 0/1.
    record: a list of times; then also return the densities of the first realisation at those times."""
    rng = np.random.default_rng(seed)
    n = len(f)
    occupied = np.flatnonzero(f > 0.5)
    V = np.zeros((runs, n, len(occupied)), dtype=float if w == 2 else complex)
    V[:, occupied, np.arange(len(occupied))] = 1
    kept, pending = [], list(record or [])
    steps = int(round(t / dt))
    for step in range(steps + 1):
        while pending and step * dt >= pending[0] - 1e-9:
            kept.append((np.abs(V[0]) ** 2).sum(axis=1))
            pending.pop(0)
        if step == steps:
            break
        for first in (0, 1):
            a = np.arange(first, n - 1, 2)
            upper, lower = V[:, a].copy(), V[:, a + 1].copy()
            if w == 2:
                angle = rng.standard_normal((runs, len(a), 1)) * math.sqrt(dt)
                c, s = np.cos(angle), np.sin(angle)
                V[:, a] = c * upper + s * lower
                V[:, a + 1] = -s * upper + c * lower
            else:
                dz = (rng.standard_normal((runs, len(a), 1)) + 1j * rng.standard_normal((runs, len(a), 1))) * math.sqrt(dt / 2)
                size = np.abs(dz)
                c, s = np.cos(size), np.sin(size) * dz / np.maximum(size, 1e-300)
                V[:, a] = c * upper - 1j * s * lower
                V[:, a + 1] = -1j * np.conj(s) * upper + c * lower
    X = (np.abs(V) ** 2).sum(axis=2)
    return (X, kept) if record is not None else X
