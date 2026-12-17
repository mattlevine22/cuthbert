"""Time a complete stochastic update. See enkf_audit.md for the baseline file."""

import argparse
import csv
import runpy
from time import perf_counter_ns

import jax
import jax.numpy as jnp
import numpy as np

from cuthbertlib.ensemble_kalman import filter_update as new
from cuthbertlib.linalg import tria

jax.config.update("jax_enable_x64", False)
modes = ["base", "fixed", "F-shared", "R-shared", "F-member", "R-member", "QR-shared"]


def run(old, n, d, subspace, writer, rng):
    """Randomly interleave synchronized JIT calls after compilation and warmup."""
    key = jax.random.key(8)
    x = jax.random.normal(key, (n, max(8, d)))
    L = jnp.linalg.cholesky(0.9 * jnp.eye(d) + 0.1 * jnp.ones((d, d)))
    args = (jax.random.key(7), x, jnp.ones(d), L, L @ L.T)

    def step(mode, k, states, y, factor, cov):
        def scale(z):
            return 1 + 0.2 * jnp.tanh(z[:d])

        def h(z):
            return z[:d]

        if mode in ("base", "fixed"):
            fn = old if mode == "base" else new
            return fn(k, states, h, factor, y, ensemble_subspace=subspace)

        def noise(z):
            s = scale(z)
            if mode.startswith("R"):
                return s[:, None] * cov * s[None, :]
            return s[:, None] * factor

        if mode == "QR-shared":
            # Alternative for dense factor callbacks. Match Cholesky column
            # signs so the same random key gives comparable perturbations.
            blocks = jax.vmap(noise)(states).transpose(1, 0, 2).reshape(d, n * d)
            root = tria(blocks / jnp.sqrt(n))
            root = root * jnp.sign(jnp.diag(root))
            return new(k, states, h, root, y, ensemble_subspace=subspace)

        return new(
            k,
            states,
            h,
            noise,
            y,
            ensemble_subspace=subspace,
            observation_noise_type="covariance" if mode.startswith("R") else "cholesky",
            member_specific_perturbations=mode.endswith("member"),
        )

    fns, results = {}, {}
    for mode in modes:
        lowered = jax.jit(step, static_argnums=0).lower(mode, *args)
        fns[mode] = lowered.compile()
        for _ in range(5):
            results[mode] = jax.block_until_ready(fns[mode](*args))
        assert all(np.isfinite(t).all() for t in results[mode])
    for a, b in [
        ("base", "fixed"),
        ("F-shared", "R-shared"),
        ("F-member", "R-member"),
        ("F-shared", "QR-shared"),
    ]:
        for u, v in zip(results[a], results[b]):
            np.testing.assert_allclose(u, v, atol=2e-4, rtol=2e-4)
    np.testing.assert_allclose(results["F-shared"][1], results["F-member"][1])
    samples = {m: [] for m in modes}
    for _ in range(100):
        for m in rng.permutation(modes):
            fn = fns[m]
            start = perf_counter_ns()
            jax.block_until_ready(fn(*args))
            samples[m].append((perf_counter_ns() - start) / 1e3)
    writer.writerows(
        (n, d, subspace, i, *(samples[m][i] for m in modes)) for i in range(100)
    )
    print(
        n,
        d,
        subspace,
        "medians",
        *(round(float(np.median(samples[m])), 2) for m in modes),
        "p95",
        *(round(float(np.percentile(samples[m], 95)), 2) for m in modes),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", help="Path to the base revision of filtering.py")
    parser.add_argument("--csv", default="update.csv")
    args = parser.parse_args()
    old = runpy.run_path(args.baseline)["update"]
    print(jax.__version__, jax.default_backend(), "float32, microseconds")
    print("N d subspace", *modes, flush=True)
    rng = np.random.default_rng(9)
    with open(args.csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["N", "d", "subspace", "trial", *modes])
        for config in [
            (128, 1, False),
            (128, 8, False),
            (256, 32, False),
            (64, 128, False),
            (64, 128, True),
        ]:
            run(old, *config, writer, rng)
