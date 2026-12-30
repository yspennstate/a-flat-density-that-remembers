"""The theorem against the moment equations, both kinds of noise, several starts; the kernel bound; a small sample."""
import math

import numpy as np

import noisevar as nv


def starts(sites):
    yield "domain wall", (sites <= 0).astype(float)
    yield "1010", (sites % 2 == 0).astype(float)
    yield "mixed steps", np.where(sites <= -3, 0.9, np.where(sites <= 4, 0.35, 0.0))
    yield "random 0/1", (np.random.default_rng(7).random(len(sites)) < 0.4).astype(float)


print("== identity against moment equations")
for w in (2, 1):
    for t in (0.5, 3.0, 12.0):
        L = int(6 * math.sqrt(2 * t)) + 26
        sites = np.arange(-L + 1, L + 1)
        for name, f in starts(sites):
            for r in (0, 4):
                exact = nv.noise_variance(f, sites, r, [t], w, h=0.01)[0]
                formula = nv.identity(f, sites, r, t, w)
                print(f"w={w} t={t:5.1f} r={r} {name:12s} moments {exact:.10f} identity {formula:.10f} "
                      f"difference {exact - formula:+.1e}", flush=True)

print("== l1 distance between J_t and (w/2) h_t")
x = np.arange(-400, 401)
k = nv.wave_numbers(2048)
for w in (2, 1):
    for t in (1.0, 4.0, 16.0, 64.0, 256.0, 1024.0):
        J = nv.J_of_x(t, x, w, k)
        h = nv.h_of_x(t, x, k)
        dist = float(np.abs(J - (w / 2) * h).sum())
        mass = float(J.sum())
        asym = 1 - 3 / (2 * math.sqrt(2 * math.pi * t)) if w == 2 else 0.5 * (1 - 1 / math.sqrt(2 * math.pi * t))
        print(f"w={w} t={t:7.1f} l1 {dist:.6f} l1*sqrt(t) {dist * math.sqrt(t):.4f} mass {mass:.6f} asymptote {asym:.6f} "
              f"min J {J.min():+.2e}", flush=True)

print("== noise realisations (2000 runs, time step 0.02) against the identity")
sites = np.arange(-23, 25)
for w in (2, 1):
    for name, f in (("domain wall", (sites <= 0).astype(float)), ("1010", (sites % 2 == 0).astype(float))):
        X = np.concatenate([nv.sample(f, 6.0, w, 250, seed=100 * w + i) for i in range(8)])
        T = X[:, sites > 0].sum(axis=1)
        dev = (T - T.mean()) ** 2
        print(f"w={w} {name:12s} t=6 sampled variance {T.var(ddof=1):.5f} +- {dev.std() / math.sqrt(len(T)):.5f} "
              f"identity {nv.identity(f, sites, 0, 6.0, w):.5f}", flush=True)
