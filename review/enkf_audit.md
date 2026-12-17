# State-dependent EnKF observation noise

Review material for the fork. Run from the Cuthbert checkout with the test dependencies installed.

```bash
PYTHONPATH=. python review/audit_enkf.py
python -m pytest -q tests/cuthbertlib/ensemble_kalman/test_filtering.py tests/cuthbert/ensemble_kalman/test_enkf.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. python review/benchmark_noise.py
```

## Correctness

The audit fixes four forecast members and an identity observation function. It calls Cuthbert's square-root Kalman update with a prior factor built from the forecast deviations. Cuthbert's `tria` reduces the concatenated noise factors, scaled by the inverse square root of the ensemble size, to a factor of the average covariance. The reference uses this same factor for every member's gain and the predictive likelihood. The audit compares the likelihood and each updated member with the reference in observation space and ensemble space, for callbacks with both `observation_noise_type="cholesky"` and `observation_noise_type="covariance"`.

With shared perturbations, each member gets an independent draw from the average covariance. With `member_specific_perturbations=True`, each draw uses that member's factor. The audit reuses the same random key in the reference and aligns QR column signs so that the seeded draws are comparable.

Additional checks cover structured noise, localization, missing observations, a three-step filter with time, controls and inflation, and a JIT derivative compared with centered finite differences. The three-step reference calls the existing fixed-factor EnKF on each stored forecast. Absolute and relative tolerances are both 1e-10.

Base commit `57169ea`, Python 3.12, CPU. The two pytest modules passed 130 cases.

```text
JAX 0.12.1, cpu, float64, key 42
Case                                         Max absolute error
dense, deterministic, subspace=False         4.44e-16
covariance, deterministic, subspace=False    4.44e-16
dense, deterministic, subspace=True          4.44e-16
covariance, deterministic, subspace=True     4.44e-16
dense, shared, subspace=False                4.44e-16
covariance, shared, subspace=False           4.44e-16
dense, shared, subspace=True                 5.55e-16
covariance, shared, subspace=True            5.55e-16
dense, individual, subspace=False            4.44e-16
covariance, individual, subspace=False       4.44e-16
dense, individual, subspace=True             4.44e-16
covariance, individual, subspace=True        4.44e-16
scalar                                       0.00e+00
diagonal                                     0.00e+00
partial observation with localization        0.00e+00
missing first, subspace=False                5.55e-17
missing first, subspace=True                 2.22e-16
all missing                                  0.00e+00
time, control and inflated forecast          0.00e+00
noise derivative                             8.64e-13
```

## Constructing a shared noise factor

Each row uses the same dense conditional noise across five implementations. The first three start with a factor. The last two start with a covariance. Compare within each group to separate the cost of aggregation from the cost of producing the inputs.

- `pmean` forms each factor product and takes the mean over a named `vmap` axis before Cholesky.
- `mean` uses `jnp.mean` on the vectorized products before Cholesky.
- `QR` uses `tria` on the scaled, concatenated factors. It avoids forming the covariance.
- `roundtrip` factors every covariance and reconstructs it before averaging and factoring the mean.
- `direct` averages the supplied covariances and factors the mean once.

The script verifies that all five results reconstruct the same covariance within float32 tolerance. Times are medians of 30 synchronized runs in randomized order after compilation and three warmups. N is the number of members and d is the observation dimension. Shared input means the callback returns identical noise for all states. The benchmark times only construction of the shared factor. It excludes the rest of the filter, individual perturbations and inter-device communication.

```text
0.12.1 cpu float32, median microseconds
input N d pmean mean QR roundtrip direct
shared 128 1 7.58 7.51 7.84 7.79 7.72
shared 128 8 37.36 43.15 31.43 45.74 17.86
shared 256 32 54.09 62.05 1225.73 70.60 57.25
shared 64 128 242.77 217.09 23015.95 321.45 193.84
varying 128 1 12.90 11.92 10.45 59.23 10.61
varying 128 8 56.08 57.69 53.13 92.94 52.61
varying 256 32 705.45 745.51 1554.74 1572.05 254.43
varying 64 128 3070.76 3022.92 21711.56 8081.64 468.79
```

For varying noise at N = 64 and d = 128, direct covariance input took 0.47 ms against 8.08 ms for the round trip. For factor input at the same size, QR took 21.71 ms against 3.07 ms for the product and Cholesky. QR was competitive for small d and may be preferable for numerical conditioning. A dense Cholesky requires a positive definite mean covariance. Individual draws from dense covariance input also require positive definite member covariances.

Across the eight cases the ratio of `pmean` to `mean` medians ranged from 0.87 to 1.12. Both reduce over members on one CPU device. This experiment cannot predict the cost of reducing a sharded ensemble.
