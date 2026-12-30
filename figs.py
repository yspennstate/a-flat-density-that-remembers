"""All figures of the paper, from exact computation; a few use 2000 noise realisations of a short circuit.
python figs.py [numbers]   writes figs/fNN.pdf"""
import math
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

import noisevar as nv

os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.makedirs("figs", exist_ok=True)
plt.rcParams.update({"font.size": 9, "figure.figsize": (5.6, 2.7), "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "pdf.fonttype": 42,
                     "savefig.bbox": "tight", "lines.linewidth": 1.3})
BLUE, ORANGE, GREEN, RED, GREY = "#1f5fa8", "#d9772b", "#2e8b57", "#b23a48", "#777777"
COL = [BLUE, ORANGE, GREEN, RED]


def chain(t, extra=26):
    L = int(6 * math.sqrt(2 * t)) + extra
    return np.arange(-L + 1, L + 1)


def wall(sites):
    return (sites <= 0).astype(float)


def neel(sites):
    return (sites % 2 == 0).astype(float)


def rule(sites, period):
    return (sites % period == 0).astype(float)


def save(fig, n):
    fig.savefig(f"figs/f{n:02d}.pdf")
    plt.close(fig)


def f01():
    fig, ax = plt.subplots(figsize=(5.6, 2.0))
    for i in range(12):
        ax.plot(i, 0, "o", ms=13, mfc=BLUE if i < 6 else "white", mec=BLUE)
    for i in range(11):
        xs = np.linspace(i + 0.18, i + 0.82, 60)
        rng = np.random.default_rng(i)
        ys = 0.06 * np.sin((xs - i) * 28 + rng.random() * 6) * np.sin((xs - i - 0.18) / 0.64 * math.pi)
        ax.plot(xs, ys + 0.0, color=ORANGE, lw=1)
    ax.axvline(5.5, color=GREY, ls="--", lw=0.9)
    ax.annotate("", xy=(11.3, 0.45), xytext=(5.5, 0.45), arrowprops=dict(arrowstyle="->", color=GREY))
    ax.text(8.4, 0.56, r"count the particles here: $T$", ha="center")
    ax.text(2.5, 0.56, "start: a pattern of filled sites", ha="center")
    ax.text(5.5, -0.52, "every bond: hopping whose strength is white noise, the same in every repetition of one run",
            ha="center")
    ax.set_xlim(-0.6, 11.6)
    ax.set_ylim(-0.7, 0.75)
    ax.axis("off")
    save(fig, 1)


def f02():
    sites = chain(8)
    f = wall(sites)
    X = nv.sample(f, 8.0, 2, 3, seed=5)
    fig, ax = plt.subplots()
    ax.plot(sites, nv.density(f, [8.0])[:, 0], color="black", label="average over noise")
    for i in range(3):
        ax.plot(sites, X[i], color=COL[i], lw=0.9, label=f"noise record {i + 1}")
    ax.set_xlim(-18, 18)
    ax.set_xlabel("site")
    ax.set_ylabel("mean occupation in one run")
    ax.legend()
    save(fig, 2)


def f03():
    sites = chain(8)
    f = neel(sites)
    X = nv.sample(f, 8.0, 2, 3, seed=6)
    fig, ax = plt.subplots()
    ax.plot(sites, nv.density(f, [8.0])[:, 0], color="black", label="average over noise")
    for i in range(3):
        ax.plot(sites, X[i], color=COL[i], lw=0.9, label=f"noise record {i + 1}")
    ax.set_xlim(-18, 18)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("site")
    ax.set_ylabel("mean occupation in one run")
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=7, columnspacing=1.0)
    save(fig, 3)


def heat(n, f_of, deviation, seed, label, cmap, vmin, vmax):
    sites = chain(8)
    f = f_of(sites)
    times = list(np.linspace(0, 8, 81))
    _, kept = nv.sample(f, 8.0, 2, 1, seed=seed, record=times)
    A = np.array(kept)
    if deviation:
        A = A - nv.density(f, np.array(times[:len(A)])).T
    keep = np.abs(sites) <= 16
    fig, ax = plt.subplots()
    im = ax.imshow(A[:, keep], origin="lower", aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax,
                   extent=(sites[keep][0] - 0.5, sites[keep][-1] + 0.5, 0, 8))
    ax.set_xlabel("site")
    ax.set_ylabel("time")
    fig.colorbar(im, ax=ax, label=label)
    save(fig, n)


def f04():
    heat(4, wall, False, 11, "occupation", "Blues", 0, 1)


def f05():
    heat(5, neel, True, 12, "occupation minus average", "RdBu_r", -0.5, 0.5)


def histogram(n, f_of, seed):
    sites = chain(6, extra=8)
    f = f_of(sites)
    X = np.concatenate([nv.sample(f, 6.0, 2, 250, seed=seed + i, dt=0.04) for i in range(4)])
    T = X[:, sites > 0].sum(axis=1)
    T = T - T.mean()
    var = nv.identity(f, sites, 0, 6.0, 2)
    fig, ax = plt.subplots()
    ax.hist(T, bins=32, density=True, color=BLUE, alpha=0.6, label="1000 noise records")
    y = np.linspace(-1.2, 1.2, 300)
    ax.plot(y, np.exp(-y * y / (2 * var)) / math.sqrt(2 * math.pi * var), color="black",
            label="normal law with the variance of the theorem")
    ax.set_xlabel(r"$T$ minus its average over noise")
    ax.set_ylabel("density")
    ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=8)
    save(fig, n)


def f06():
    histogram(6, wall, 400)


def f07():
    histogram(7, neel, 500)


def variance_vs_t(n, f_of, limit, seed):
    ts = np.concatenate([np.linspace(0.05, 2, 14), np.linspace(2.5, 30, 24)])
    sites = chain(30)
    f = f_of(sites)
    line = [nv.identity(f, sites, 0, t, 2) for t in ts]
    pts = [0.5, 1, 2, 4, 8, 16, 30]
    mom = nv.noise_variance(f, sites, 0, pts, 2)
    st = [1, 2, 4, 8]
    smp, err = [], []
    for t in st:
        s2 = chain(t, extra=8)
        X = np.concatenate([nv.sample(f_of(s2), float(t), 2, 250, seed=seed + 17 * i + int(t), dt=0.04)
                            for i in range(2)])
        T = X[:, s2 > 0].sum(axis=1)
        smp.append(T.var(ddof=1))
        err.append(((T - T.mean()) ** 2).std() / math.sqrt(len(T)))
    fig, ax = plt.subplots()
    ax.plot(ts, line, color=BLUE, label="theorem")
    ax.plot(pts, mom, "o", mfc="none", color="black", label="moment equations")
    ax.errorbar(st, smp, yerr=2 * np.array(err), fmt="s", ms=3, color=ORANGE, label="500 noise records")
    ax.axhline(limit, color=GREY, ls="--", lw=0.9, label="limit")
    ax.set_xlabel("time")
    ax.set_ylabel("variance of $T$ over noise")
    ax.legend()
    save(fig, n)


def f08():
    variance_vs_t(8, wall, 1 / (2 * math.pi), 800)


def f09():
    variance_vs_t(9, neel, 1 / 8, 900)


def f10():
    fig, ax = plt.subplots()
    for i, t in enumerate((5.0, 20.0, 80.0)):
        sites = chain(t)
        rs = np.arange(0, int(2.6 * math.sqrt(2 * t)) + 1)
        sig = math.sqrt(2 * t)
        vals = [nv.identity(wall(sites), sites, int(r), t, 2, ns=120) for r in rs]
        ax.plot(rs / sig, vals, "o-", ms=3, color=COL[i], label=f"$t={t:g}$")
    y = np.linspace(0, 2.6, 200)
    ax.plot(y, np.exp(-y * y) / (2 * math.pi), color="black", ls="--", label=r"$e^{-r^2/2t}/2\pi$")
    ax.set_xlabel(r"$r/\sqrt{2t}$")
    ax.set_ylabel("variance of $T_r$")
    ax.legend()
    save(fig, 10)


def profiles(n, f_of, times, lim):
    sites = chain(16)
    f = f_of(sites)
    fig, axes = plt.subplots(1, 2, figsize=(5.8, 2.5))
    rho = nv.density(f, np.array(times))
    for i, s in enumerate(times):
        axes[0].plot(sites, rho[:, i], color=COL[i], label=f"$s={s:g}$")
        axes[1].plot(sites[:-1] + 0.5, (rho[1:, i] - rho[:-1, i]) ** 2, color=COL[i])
    for ax in axes:
        ax.set_xlim(-lim, lim)
        ax.set_xlabel("site")
    axes[0].set_ylabel(r"mean density $\rho_a(s)$")
    axes[1].set_ylabel(r"source $q_a(s)$")
    axes[1].set_yscale("log" if n == 12 else "linear")
    axes[0].legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=7, handlelength=1.2,
                   columnspacing=0.8)
    fig.tight_layout()
    save(fig, n)


def f11():
    profiles(11, wall, [1, 4, 16], 14)


def f12():
    profiles(12, neel, [0.05, 0.2, 0.6], 8)


def f13():
    fig, axes = plt.subplots(1, 3, figsize=(5.9, 2.2))
    for ax, t in zip(axes, (2.0, 10.0, 50.0)):
        x = np.arange(-int(3 * math.sqrt(t)) - 2, int(3 * math.sqrt(t)) + 3)
        ax.plot(x, nv.J_of_x(t, x, 2), "o", ms=3, color=BLUE, label=r"$J_t$")
        ax.plot(x, nv.h_of_x(t, x), color="black", lw=0.9, label=r"$h_t$")
        ax.set_title(f"$t={t:g}$", fontsize=9)
        ax.set_xlabel("$x$")
    axes[0].legend()
    fig.tight_layout()
    save(fig, 13)


def f14():
    fig, ax = plt.subplots()
    for i, t in enumerate((10.0, 50.0, 250.0)):
        x = np.arange(0, int(3 * math.sqrt(t)) + 1)
        ax.plot(x / math.sqrt(t), nv.J_of_x(t, x, 2) / nv.h_of_x(t, x), "o-", ms=3, color=COL[i], label=f"real, $t={t:g}$")
        ax.plot(x / math.sqrt(t), nv.J_of_x(t, x, 1) / nv.h_of_x(t, x), "s--", ms=2.5, color=COL[i], label=f"complex, $t={t:g}$")
    for y in (1, 0.5):
        ax.axhline(y, color=GREY, lw=0.7)
    ax.set_xlabel(r"$x/\sqrt{t}$")
    ax.set_ylabel(r"$J_t(x)/h_t(x)$")
    ax.set_ylim(0.3, 1.2)
    ax.legend(ncol=3, fontsize=7)
    save(fig, 14)


def f15():
    fig, axes = plt.subplots(1, 2, figsize=(5.8, 2.5))
    k = np.linspace(0.005, math.pi - 0.005, 300)
    for ax, w in zip(axes, (2, 1)):
        t = 10.0
        J = nv.J_of_k(t, k, w)
        pole = w / (w + 1) * np.exp(-(1 - np.cos(k)) * t)
        ax.plot(k, J, color=BLUE, label=r"$J_t(k)$")
        ax.plot(k, pole, color=ORANGE, label=rf"pole, ${w}/{w + 1}$ of a walk")
        ax.plot(k, J - pole, color=GREEN, label="the rest")
        ax.plot(k, (w / 2) * np.exp(-(1 - np.cos(k)) * t), color="black", ls="--", lw=0.9, label=r"$\frac{w}{2}h_t(k)$")
        ax.set_title("real noise" if w == 2 else "complex noise", fontsize=9)
        ax.set_xlabel("$k$")
        ax.set_xlim(0, 1.6)
        ax.legend(fontsize=7)
    fig.tight_layout()
    save(fig, 15)


def f16():
    fig, ax = plt.subplots()
    ts = np.logspace(-1, 3, 60)
    for w, c, name in ((2, BLUE, "real"), (1, ORANGE, "complex")):
        ax.semilogx(ts, [nv.J_of_k(t, np.array([1e-4]), w)[0] for t in ts], color=c, label=f"{name} noise")
        tail = ts[ts > 1]
        asym = 1 - 3 / (2 * np.sqrt(2 * math.pi * tail)) if w == 2 else 0.5 * (1 - 1 / np.sqrt(2 * math.pi * tail))
        ax.semilogx(tail, asym, color="black", ls="--", lw=0.9)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("$t$")
    ax.set_ylabel(r"total weight $\sum_xJ_t(x)$")
    ax.legend()
    save(fig, 16)


def f17():
    x = np.arange(-500, 501)
    k = nv.wave_numbers(2048)
    ts = np.logspace(-0.5, 3.2, 24)
    fig, ax = plt.subplots()
    for w, c, name in ((2, BLUE, "real"), (1, ORANGE, "complex")):
        d = [np.abs(nv.J_of_x(t, x, w, k) - (w / 2) * nv.h_of_x(t, x, k)).sum() for t in ts]
        ax.loglog(ts, d, "o-", ms=3, color=c, label=f"{name} noise")
    ax.loglog(ts, 0.62 / np.sqrt(ts), color=GREY, ls="--", lw=0.9, label=r"$0.62/\sqrt{t}$")
    ax.loglog(ts, 0.2 / np.sqrt(ts), color=GREY, ls=":", lw=0.9, label=r"$0.2/\sqrt{t}$")
    ax.set_xlabel("$t$")
    ax.set_ylabel(r"$\sum_x|J_t(x)-\frac{w}{2}h_t(x)|$")
    ax.legend()
    save(fig, 17)


def f18():
    ts = np.logspace(0, 2.5, 14)
    fig, ax = plt.subplots()
    starts = (("domain wall", wall), ("1010", neel), ("1000", lambda s: rule(s, 4)),
              ("random 0/1", lambda s: (np.random.default_rng(3).random(len(s)) < 0.5).astype(float)))
    for i, (name, f_of) in enumerate(starts):
        err = []
        for t in ts:
            sites = chain(t)
            f = f_of(sites)
            err.append(abs(nv.identity(f, sites, 0, t, 2, ns=120) - nv.hydrodynamic(f, sites, 0, t, 2, ns=120)))
        ax.loglog(ts, err, "o-", ms=3, color=COL[i], label=name)
    ax.loglog(ts, 0.15 / np.sqrt(ts), color=GREY, ls="--", lw=0.9, label=r"$\propto t^{-1/2}$")
    ax.set_xlabel("$t$")
    ax.set_ylabel("exact minus long time form")
    ax.legend()
    save(fig, 18)


def f19():
    ts = np.concatenate([np.linspace(0.05, 3, 20), np.linspace(3.5, 80, 30)])
    sites = chain(80)
    fig, ax = plt.subplots()
    for i, p in enumerate((2, 3, 4)):
        f = rule(sites, p)
        ax.plot(ts, [nv.identity(f, sites, 0, t, 2, ns=120) for t in ts], color=COL[i], label=f"one filled site in {p}")
        ax.axhline((1 / p) * (1 - 1 / p) / 2, color=COL[i], ls="--", lw=0.8)
    ax.set_xlabel("$t$")
    ax.set_ylabel("variance of $T$")
    ax.set_ylim(0, 0.14)
    ax.legend(loc="lower right")
    save(fig, 19)


def f20():
    t = 200.0
    sites = chain(t)
    fig, ax = plt.subplots()
    m = np.linspace(0, 1, 200)
    for w, c, name in ((2, BLUE, "real"), (1, ORANGE, "complex")):
        ax.plot(m, w / 4 * m * (1 - m), color=c, label=rf"${'m(1-m)/2' if w == 2 else 'm(1-m)/4'}$")
        pts, vals = [], []
        for num, den in ((1, 8), (1, 4), (1, 3), (1, 2), (2, 3), (3, 4), (7, 8)):
            f = (np.mod(sites * num, den) < num).astype(float)
            pts.append(num / den)
            vals.append(nv.identity(f, sites, 0, t, w))
        ax.plot(pts, vals, "o", color=c, mfc="none", label=f"{name} noise, periodic start, $t=200$")
    ax.set_xlabel("filling $m$")
    ax.set_ylabel("variance of $T$")
    ax.legend(fontsize=7)
    save(fig, 20)


def f21():
    ts = np.concatenate([np.linspace(0.05, 3, 14), np.linspace(3.5, 30, 12)])
    sites = chain(30)
    fig, ax = plt.subplots()
    for seed, c in ((1, BLUE), (2, ORANGE), (3, GREEN)):
        f = (np.random.default_rng(seed).random(len(sites)) < 0.5).astype(float)
        ax.plot(ts, [nv.identity(f, sites, 0, t, 2, ns=60) for t in ts], color=c, lw=1,
                label=f"random filled or empty sites, sample {seed}")
    ax.plot(ts, [nv.identity(np.full(len(sites), 0.5), sites, 0, t, 2, ns=40) for t in ts], color="black",
            label="every site half filled (mixed state)")
    ax.axhline(1 / 8, color=GREY, ls="--", lw=0.9)
    ax.set_xlabel("$t$")
    ax.set_ylabel("variance of $T$")
    ax.legend(fontsize=7, loc="center right")
    save(fig, 21)


def f22():
    ts = np.concatenate([np.linspace(0.05, 3, 14), np.linspace(3.5, 30, 12)])
    sites = chain(30)
    fig, ax = plt.subplots()
    for w, c, name in ((2, BLUE, "real"), (1, ORANGE, "complex")):
        ax.plot(ts, [nv.identity(wall(sites), sites, 0, t, w, ns=60) for t in ts], color=c, label=f"{name} noise")
        ax.axhline(w / (4 * math.pi), color=c, ls="--", lw=0.8)
    ax.set_xlabel("$t$")
    ax.set_ylabel("variance of $T$, domain wall")
    ax.set_ylim(0, 0.18)
    ax.legend(loc="lower right")
    save(fig, 22)


def f23():
    ts = [0.25, 0.5, 1, 2, 4, 8, 16, 32, 64]
    sites = chain(64)
    mid = int(np.flatnonzero(sites == 0)[0])
    fig, ax = plt.subplots()
    for i, p in enumerate((2, 4)):
        vals = [(W[mid, mid + 1] + W[mid + 1, mid + 2] + W[mid + 2, mid + 3] + W[mid + 3, mid + 4]) / 4
                for _, W, _ in nv.moments(rule(sites, p), ts, 2)]
        m = 1 / p
        ax.loglog(ts, vals, "o", color=COL[i], label=f"one filled site in {p}")
        fine = np.logspace(-0.6, 1.85, 100)
        ax.loglog(fine, m * (1 - m) / np.sqrt(8 * math.pi * fine), color=COL[i], ls="--", lw=0.9)
    ax.set_xlabel("$s$")
    ax.set_ylabel(r"mean square coherence $\mathbf{E}|X_{a,a+1}(s)|^2$")
    ax.legend()
    save(fig, 23)


def f24():
    sites = chain(20)
    (_, W, _), = list(nv.moments(wall(sites), [20.0], 2))
    keep = np.abs(sites) <= 24
    A = W[np.ix_(keep, keep)].copy()
    np.fill_diagonal(A, np.nan)
    fig, ax = plt.subplots(figsize=(3.8, 3.0))
    lo, hi = sites[keep][0] - 0.5, sites[keep][-1] + 0.5
    im = ax.imshow(np.log10(A + 1e-12), origin="lower", cmap="magma", vmin=-5, vmax=-1.3, extent=(lo, hi, lo, hi))
    ax.set_xlabel("$n$")
    ax.set_ylabel("$m$")
    fig.colorbar(im, ax=ax, label=r"$\log_{10}\mathbf{E}|X_{mn}|^2$")
    save(fig, 24)


def f25():
    ts = [1, 2, 4, 8, 16, 32, 64]
    sites = chain(64)
    f = wall(sites)
    tail = sites > 0
    quantum, noise = [], []
    for t, W, P in nv.moments(f, ts, 2):
        rho = nv.density(f, [t])[:, 0]
        quantum.append(rho[tail].sum() - W[np.ix_(tail, tail)].sum())
        noise.append(float(tail @ nv.covariance(W, P, rho) @ tail))
    fig, axes = plt.subplots(1, 2, figsize=(5.8, 2.5))
    axes[0].loglog(ts, quantum, "o-", ms=3, color=BLUE, label="between shots of one record")
    axes[0].loglog(ts, noise, "s-", ms=3, color=ORANGE, label="between noise records")
    axes[0].set_xlabel("$t$")
    axes[0].set_ylabel("variance")
    axes[0].legend(fontsize=7)
    axes[1].loglog(ts, np.array(quantum) / np.array(noise), "o-", ms=3, color=GREEN)
    axes[1].set_xlabel("$t$")
    axes[1].set_ylabel("shots at which both are equal")
    fig.tight_layout()
    save(fig, 25)


def f26():
    ts = [4, 8, 16, 32, 64]
    a, b = [], []
    for t in ts:
        sites = chain(t)
        f = wall(sites)
        start = time.perf_counter()
        nv.identity(f, sites, 0, float(t), 2, nk=512, ns=80)
        a.append(time.perf_counter() - start)
        start = time.perf_counter()
        nv.noise_variance(f, sites, 0, [float(t)], 2)
        b.append(time.perf_counter() - start)
    fig, ax = plt.subplots()
    ax.loglog(ts, b, "s-", ms=3, color=ORANGE, label=r"moment equations ($N^2$ unknowns)")
    ax.loglog(ts, a, "o-", ms=3, color=BLUE, label="the formula")
    ax.set_xlabel("$t$")
    ax.set_ylabel("seconds, one core")
    ax.set_xticks(ts)
    ax.set_xticklabels([str(t) for t in ts])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.legend()
    save(fig, 26)


def f27():
    from check_field_lib import limit
    sites = np.arange(-79, 81)
    start = (sites % 2 == 0).astype(float)
    ys = np.arange(-60, 61)
    ratios = np.array([1.0, 1.25, 1.5, 2.0, 2.5, 3.0])
    fig, axes = plt.subplots(1, 2, figsize=(5.9, 2.5))
    for i, (t1, W, P) in enumerate(nv.moments(start, [8.0, 32.0], 2)):
        C = nv.covariance(W, P, nv.density(start, [t1])[:, 0])
        walls = (sites[:, None] > ys[None, :]).astype(float)
        row = walls.T @ C @ (sites > 0).astype(float)
        x = ys / math.sqrt(t1)
        keep = np.abs(x) <= 4
        axes[0].plot(x[keep], row[keep], color=COL[i], lw=1.1, label=f"$t={t1:g}$")
        vals = [row[ys == 0][0]]
        for r in ratios[1:]:
            kernel = nv.density((sites == 0).astype(float), [(r - 1) * t1])[:, 0]
            vals.append(float(np.array([kernel[sites == y][0] for y in ys]) @ row))
        axes[1].plot(ratios, vals, "o-", ms=3, color=COL[i], lw=1.1, label=f"$t_1={t1:g}$")
    xs = np.linspace(-4, 4, 161)
    axes[0].plot(xs, [0.125 * math.erfc(abs(v) / math.sqrt(8)) for v in xs], "k--", lw=0.9, label="limit")
    rs = np.linspace(1, 3, 80)
    axes[1].plot(rs, [limit(2, 0.25, 0, 1, r) for r in rs], "k--", lw=0.9, label="limit")
    axes[0].set_xlabel(r"distance$\,/\sqrt{t}$")
    axes[0].set_ylabel("covariance")
    axes[1].set_xlabel("$t_2/t_1$")
    axes[0].legend(fontsize=7)
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    save(fig, 27)


if __name__ == "__main__":
    wanted = [int(x) for x in sys.argv[1:]] or range(1, 28)
    for n in wanted:
        start = time.perf_counter()
        globals()[f"f{n:02d}"]()
        print(f"figure {n:02d} {time.perf_counter() - start:.1f} s", flush=True)
