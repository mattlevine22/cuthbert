"""Compare construction of the shared dense noise factor. Run on CPU with JAX."""

from statistics import median
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from cuthbertlib.linalg import tria


def benchmark(n, d, shared):
    """Time two input representations separately using identical conditional noise."""
    key = jax.random.key(n + d)
    states = jax.random.normal(key, (n, d))
    factor = jnp.linalg.cholesky(0.9 * jnp.eye(d) + 0.1 * jnp.ones((d, d)))
    inputs = states, factor, factor @ factor.T

    def aggregate(method, x, base_factor, base_covariance):
        def scale(member):
            return (
                jnp.ones_like(base_factor[:, 0])
                if shared
                else 1 + 0.2 * jnp.tanh(member)
            )

        def get_factor(member):
            return scale(member)[:, None] * base_factor

        def covariance(member):
            if method in ("direct", "roundtrip"):
                s = scale(member)
                matrix = s[:, None] * base_covariance * s[None, :]
                if method == "direct":
                    return matrix
                lower = jnp.linalg.cholesky(matrix)
            else:
                lower = get_factor(member)
            return lower @ lower.T

        if method == "QR":
            factors = jax.vmap(get_factor)(x)
            return tria(factors.transpose(1, 0, 2).reshape(d, n * d) / jnp.sqrt(n))
        if method == "mean":
            average = jnp.mean(jax.vmap(covariance)(x), axis=0)
        else:

            def reduce_members(member):
                return jax.lax.pmean(covariance(member), "members")

            average = jax.vmap(reduce_members, axis_name="members", out_axes=None)(x)
        return jnp.linalg.cholesky(average)

    methods = ["pmean", "mean", "QR", "roundtrip", "direct"]
    timings = {name: [] for name in methods}
    functions = {}
    for method in methods:
        fn = jax.jit(aggregate, static_argnums=0).lower(method, *inputs).compile()
        functions[method] = fn
        for _ in range(3):
            result = fn(*inputs).block_until_ready()
        if method == "pmean":
            reference = result @ result.T
        np.testing.assert_allclose(result @ result.T, reference, rtol=2e-4, atol=2e-5)

    rng = np.random.default_rng(10)
    for _ in range(30):
        for method in rng.permutation(methods):
            fn = functions[method]
            start = perf_counter()
            fn(*inputs).block_until_ready()
            timings[method].append((perf_counter() - start) * 1e6)
    times = [median(timings[method]) for method in methods]
    print(
        "shared" if shared else "varying",
        n,
        d,
        *(f"{t:.2f}" for t in times),
        flush=True,
    )


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", False)
    print(jax.__version__, jax.default_backend(), "float32, median microseconds")
    print("input N d pmean mean QR roundtrip direct")
    for shared_noise in (True, False):
        for size, dim in [(128, 1), (128, 8), (256, 32), (64, 128)]:
            benchmark(size, dim, shared_noise)
