"""Reproduce open EnKF review questions. These are diagnostics, not passing tests."""

import jax
import jax.numpy as jnp

from cuthbertlib.ensemble_kalman import filter_update
from cuthbertlib.linalg import tria

jax.config.update("jax_enable_x64", False)
key = jax.random.key(0)


def identity(x):
    """Return all components."""
    return x


def close_to_singular():
    """Compare Cholesky of the mean product with QR on the supplied factors."""
    x = jnp.array([[1.0, 0.0], [2.0, 0.0], [1.0, 1.0]])
    y = jnp.zeros(2)

    def factor(z):
        return jnp.array([[1.0, 0.0], [1.0, 1e-4 * z[0]]])

    blocks = jax.vmap(factor)(x).transpose(1, 0, 2).reshape(2, -1)
    root = tria(blocks / jnp.sqrt(len(x)))
    for name, source in [("factor callback", factor), ("stacked QR", root)]:
        updated, score = filter_update(key, x, identity, source, y, perturbed_obs=False)
        print(name, "finite states", jnp.isfinite(updated).all(), "score", score)


def zero_noise():
    """An individual conditional covariance may be singular despite a PD mean."""
    x = jnp.array([[0.0, 1.0], [1.0, 1.0], [2.0, -2.0]])

    def covariance(z):
        return jnp.diag(jnp.array([z[0] ** 2, 1.0]))

    def factor(z):
        return jnp.diag(jnp.array([z[0], 1.0]))

    for fn in (covariance, factor):
        kind = "covariance" if fn is covariance else "cholesky"
        for member in (False, True):
            updated, score = filter_update(
                key,
                x,
                identity,
                fn,
                jnp.array([1.0, 2.0]),
                member_specific_perturbations=member,
                observation_noise_type="covariance" if fn is covariance else "cholesky",
            )
            print(
                kind, "per member", member, "first member", updated[0], "score", score
            )


def diagonal_length():
    """Verify whether a callback with the wrong dimension fails explicitly."""
    x = jnp.array([[0.0, 1.0, 2.0], [1.0, 1.0, -1.0], [2.0, -2.0, 1.0]])
    for diagonal in [[1.0, 2.0], [1.0, 2.0, 2.0], [1.0, 2.0, 2.0, 999.0]]:
        try:
            _, score = filter_update(
                key,
                x,
                identity,
                lambda z, values=diagonal: jnp.asarray(values),
                jnp.ones(3),
                ensemble_subspace=True,
            )
            print(diagonal, "score", score)
        except ValueError as error:
            print(diagonal, error)


if __name__ == "__main__":
    print(jax.__version__, jax.default_backend(), "float32")
    close_to_singular()
    zero_noise()
    diagonal_length()
