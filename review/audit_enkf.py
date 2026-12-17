"""Review only. Run with PYTHONPATH=. python review/audit_enkf.py from Cuthbert."""

import jax
import jax.numpy as jnp
import numpy as np

from cuthbert import filter as run_filter
from cuthbert.ensemble_kalman import ensemble_kalman_filter
from cuthbertlib.ensemble_kalman import filter_update
from cuthbertlib.kalman.filtering import update as kalman_update
from cuthbertlib.linalg import tria

jax.config.update("jax_enable_x64", True)
key = jax.random.key(42)
members = jnp.array([[-1.0, 0.4], [0.2, -1.2], [1.3, 0.5], [0.6, 0.0]])
y = jnp.array([0.4, -0.2])


def check(label, actual, expected):
    """Fail on nonfinite values or a discrepancy above numerical tolerance."""
    errors = []
    for value, reference in zip(
        jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True
    ):
        np.testing.assert_allclose(
            value, reference, atol=1e-10, rtol=1e-10, equal_nan=False
        )
        errors.append(float(jnp.max(jnp.abs(value - reference))))
    print(f"{label:44} {max(errors):.2e}")


def dense(x):
    """Return a factor with state-dependent diagonal and cross terms."""
    return jnp.array([[0.6 + x[0] ** 2, 0.0], [0.1 * x[1], 0.8]])


def reference_update(observed, mode):
    """Use Cuthbert's square-root Kalman update for each member's mean."""
    factors = jax.vmap(dense)(members)
    prior = tria((members - members.mean(0)).T / jnp.sqrt(len(members) - 1))
    noise = tria(jnp.concatenate(list(factors), axis=1) / jnp.sqrt(len(members)))
    # Align QR column signs with the lower factor used for seeded shared draws.
    noise = noise * jnp.sign(jnp.diag(noise))
    args = prior, jnp.eye(y.size), jnp.zeros_like(y), noise
    _, score = kalman_update(members.mean(0), *args, observed)
    observations = jnp.broadcast_to(observed, members.shape)
    standard_normals = jax.random.normal(key, members.T.shape).T
    if mode == "shared":
        observations += standard_normals @ noise.T
    if mode == "individual":
        observations += jax.vmap(jnp.matmul)(factors, standard_normals)

    def correct(state, observation):
        (mean, _), _ = kalman_update(state, *args, observation)
        return mean

    return jax.vmap(correct)(members, observations), score


def audit_update():
    """Check both callback representations against the Kalman reference."""

    def covariance(x):
        lower = dense(x)
        return lower @ lower.T

    for mode in ("deterministic", "shared", "individual"):
        expected = reference_update(y, mode)
        for subspace in (False, True):
            for kind, callback in (("cholesky", dense), ("covariance", covariance)):
                result = filter_update(
                    key,
                    members,
                    lambda x: x,
                    callback,
                    y,
                    perturbed_obs=mode != "deterministic",
                    ensemble_subspace=subspace,
                    observation_noise_type=kind,
                    member_specific_perturbations=mode == "individual",
                )
                check(
                    f"{callback.__name__}, {mode}, subspace={subspace}",
                    result,
                    expected,
                )


def audit_structure():
    """Exercise structured factors, localization and missing dimensions."""
    for name, factor in [
        ("scalar", lambda x: 0.5 + x[0] ** 2),
        ("diagonal", lambda x: 0.5 + x**2),
    ]:
        std = jnp.sqrt(jnp.mean(jax.vmap(factor)(members) ** 2, axis=0))

        def run(noise):
            return filter_update(
                key, members, lambda x: x, noise, y, ensemble_subspace=True
            )

        check(name, run(factor), run(std))
    partial_y = y.at[1].set(jnp.nan)
    result = filter_update(
        key,
        members,
        lambda x: x,
        dense,
        partial_y,
        perturbed_obs=False,
        cross_covariance_modifier=lambda covariance: covariance * jnp.eye(2),
    )
    fixed = tria(
        jnp.concatenate([dense(x) for x in members], axis=1) / jnp.sqrt(len(members))
    )
    expected = filter_update(
        key,
        members,
        lambda x: x,
        fixed,
        partial_y,
        perturbed_obs=False,
        cross_covariance_modifier=lambda covariance: covariance * jnp.eye(2),
    )
    check("partial observation with localization", result, expected)
    # Masking the first observation still leaves a correlated draw in the second.
    missing_first = y.at[0].set(jnp.nan)
    expected = reference_update(missing_first, "individual")
    for subspace in (False, True):
        result = filter_update(
            key,
            members,
            lambda x: x,
            dense,
            missing_first,
            member_specific_perturbations=True,
            ensemble_subspace=subspace,
        )
        check(f"missing first, subspace={subspace}", result, expected)
    result = filter_update(key, members, lambda x: x, dense, jnp.full_like(y, jnp.nan))
    check("all missing", result, (members, 0.0))


def audit_scan():
    """Recompute each predictive density using the stored forecast at its own time."""
    times = jnp.array([0.0, 0.5, 1.3])
    controls = jnp.array([0.4, -0.6, 0.2])
    data = jnp.array([0.3, -0.5, 0.8])

    def get_observations(model_inputs):
        t, u, value = model_inputs

        def factor(x):
            return jnp.array([[0.5 + 0.2 * x[0] ** 2 + 0.1 * u + 0.05 * t]])

        return lambda x: x, factor, value[None]

    model = ensemble_kalman_filter.build_filter(
        init_sample=lambda key: jax.random.normal(key, (1,)),
        get_dynamics=lambda model_inputs: lambda x, k: x * 0.9,
        get_observations=get_observations,
        n_particles=16,
        inflation=0.1,
        store_predicted_ensemble=True,
    )
    states = run_filter(
        model,
        (times, controls, data),
        model.init_prepare(key=key),
        parallel=False,
        key=jax.random.key(12),
    )
    x = states.predicted_ensemble[1:, :, 0]

    def score(forecast, time, control, observed):
        h, factor, observation = get_observations((time, control, observed))
        factors = jax.vmap(factor)(forecast[:, None])
        fixed = tria(factors.reshape(1, -1) / jnp.sqrt(len(factors)))
        return filter_update(key, forecast[:, None], h, fixed, observation)[1]

    scores = jax.vmap(score)(x, times, controls, data)
    check(
        "time, control and inflated forecast",
        states.log_normalizing_constant[1:],
        scores.cumsum(),
    )


def audit_gradient():
    """Check the JIT gradient of the score against centered finite differences."""

    def score(a):
        return filter_update(key, members, lambda x: x, lambda x: a * dense(x), y)[1]

    step = 1e-5
    numerical = (score(1.0 + step) - score(1.0 - step)) / (2 * step)
    check("noise derivative", jax.jit(jax.grad(score))(1.0), numerical)


def audit_public_options():
    """Compare both representations after several steps, including perturbations."""
    data = jnp.array([[0.3, 0.1], [-0.5, 0.2], [0.8, 0.5]])

    def run(scale, kind, individual):
        def get_observations(model_inputs):
            def noise(x):
                lower = scale * dense(x)
                return lower if kind == "cholesky" else lower @ lower.T

            return lambda x: x, noise, model_inputs

        model = ensemble_kalman_filter.build_filter(
            init_sample=lambda key: jax.random.normal(key, (2,)),
            get_dynamics=lambda model_inputs: lambda x, k: x * 0.9,
            get_observations=get_observations,
            n_particles=16,
            member_specific_perturbations=individual,
            observation_noise_type=kind,
        )
        states = run_filter(
            model,
            data,
            model.init_prepare(key=key),
            parallel=False,
            key=jax.random.key(12),
        )
        return states.ensemble[1:], states.log_normalizing_constant[1:]

    compiled = jax.jit(run, static_argnums=(1, 2))
    for individual in (False, True):
        expected = compiled(1.0, "cholesky", individual)
        actual = compiled(1.0, "covariance", individual)
        check(f"public scan, individual={individual}", actual, expected)
    assert not jnp.allclose(
        compiled(1.0, "covariance", True)[0], compiled(1.0, "covariance", False)[0]
    )

    def score(scale):
        return compiled(scale, "covariance", True)[1][-1]

    step = 1e-5
    numerical = (score(1.0 + step) - score(1.0 - step)) / (2 * step)
    check(
        "gradient through conditional draws", jax.jit(jax.grad(score))(1.0), numerical
    )


if __name__ == "__main__":
    print(f"JAX {jax.__version__}, {jax.default_backend()}, float64, key 42")
    print("Case                                         Max absolute error")
    audit_update()
    audit_structure()
    audit_scan()
    audit_gradient()
    audit_public_options()
