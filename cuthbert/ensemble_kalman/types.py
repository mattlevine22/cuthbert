"""Provides types for EnKF callback functions."""

from typing import Protocol

from cuthbertlib.ensemble_kalman.filtering import (
    DynamicsFn,
    ObservationFn,
    ObservationNoiseFn,
)
from cuthbertlib.types import Array, ArrayTreeLike, KeyArray


class InitSample(Protocol):
    """Protocol for sampling from the initial distribution."""

    def __call__(self, key: KeyArray) -> Array:
        """Sample from the initial distribution.

        Args:
            key: JAX PRNG key.

        Returns:
            Sample from the initial distribution, shape (x_dim,).
        """
        ...


class GetEnKFDynamics(Protocol):
    """Protocol for getting dynamics function that describes the general simulator p(x_{t+1} | x_t)."""

    def __call__(self, model_inputs: ArrayTreeLike) -> DynamicsFn:
        """Get dynamics function that describes the general simulator p(x_{t+1} | x_t) from model inputs.

        Args:
            model_inputs: Model inputs.

        Returns:
            Dynamics function that describes the general simulator (x_t, key) -> x_{t+1} ~ p(x_{t+1} | x_t).
        """
        ...


class GetEnKFObservations(Protocol):
    """Supply the observation function, noise and observation to the EnKF."""

    def __call__(
        self, model_inputs: ArrayTreeLike
    ) -> tuple[ObservationFn, Array | ObservationNoiseFn, Array]:
        """Get observation parameters for the current step.

        Args:
            model_inputs: Model inputs.

        Returns:
            Tuple (h, noise, y). The second entry is an array or a function
            returning an array, interpreted according to ``observation_noise_type``.
            Both callbacks can capture time and controls from model_inputs,
            e.g. ``lambda x: factor(x, model_inputs.u, model_inputs.time)``.
        """
        ...


class ModifyCrossCovariance(Protocol):
    """Protocol for modifying an EnKF cross-covariance."""

    def __call__(self, cross_covariance: Array, model_inputs: ArrayTreeLike) -> Array:
        """Modify an empirical state-observation cross-covariance.

        Args:
            cross_covariance: Empirical state-observation cross-covariance.
            model_inputs: Model inputs.

        Returns:
            Modified state-observation cross-covariance.
        """
        ...


class ConstructCholInnovationCovariance(Protocol):
    """Protocol for constructing an EnKF innovation covariance factor."""

    def __call__(
        self,
        normalized_observation_deviations: Array,
        chol_observation_covariance: Array,
        model_inputs: ArrayTreeLike,
    ) -> Array:
        """Construct a generalized Cholesky factor of an innovation covariance.

        Args:
            normalized_observation_deviations: Observation deviations transposed
                and divided by the square root of one less than the ensemble size,
                shape (y_dim, n_particles).
            chol_observation_covariance: Cholesky factor of the observation noise
                covariance, shape (y_dim, y_dim).
            model_inputs: Model inputs.

        Returns:
            Generalized Cholesky factor of the complete innovation covariance,
            shape (y_dim, y_dim).
        """
        ...
