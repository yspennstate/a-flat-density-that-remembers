# A flat density that remembers: exact fluctuations from one noise record to another

The paper is `a-flat-density-that-remembers.tex` / `a-flat-density-that-remembers.pdf`; figure files are in `figs/`.

## Abstract

A quantum system is driven by white noise. For one record of the noise the expectation of an observable is a number, and it changes from record to record. We give an exact formula for its variance, with a proof of a few lines: pair the averaged state with the observable carried back through the noise, coupling by coupling. For free fermions with noisy hopping on any graph this becomes the squared gradient of the average density, weighted by coherences. On the chain the weight is one kernel, the mean square coherence of a domain wall. It is explicit, and it approaches the heat kernel. So if every other site is filled at the start, the average density is flat after a time of order one, yet with real noise the variance of the number of particles beyond a point tends to 1/8 and stays there. From every starting profile the fluctuations are Gaussian in the limit.

## Programs

Python 3 (matplotlib, numpy). Saved output is in the `.out` files.

- `check_field_lib.py`: The limit covariance of the fluctuation field for periodic starts, d = distance, t1 <= t2.
- `check_general.py`: Exact checks, on small systems, of the variance formula read backwards along the noise.
- `check_theorem.py`: The theorem against the moment equations, both kinds of noise, several starts; the kernel bound; a small sample.
- `figs.py`: All figures of the paper, from exact computation; a few use 2000 noise realisations of a short circuit. python figs.py [numbers] writes figs/fNN.pdf
- `noisevar.py`: Free fermions with noisy hopping on a chain: the variance over the noise of the number of particles beyond r.
