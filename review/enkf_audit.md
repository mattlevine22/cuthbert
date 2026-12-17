# EnKF observation noise | Review notes

The final commit is for review on this fork. Removing it leaves the EnKF implementation, API documentation and permanent tests. The timing scripts use the same branch as the tests. No changes to shared linear algebra are needed to run them.

## Reproduce

Run from the Cuthbert checkout with its test dependencies installed. The comparison uses the original `update` function from `57169ea` with the same unchanged numerical helpers. The benchmark imports the local baseline file supplied on the command line. Use the tracked revision below.

```bash
export PYTHONPATH=.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu
python -m pytest -q tests/cuthbertlib/ensemble_kalman tests/cuthbert/ensemble_kalman
python review/audit_enkf.py
python review/edge_cases.py
tmpdir=$(mktemp -d)
git show 57169eae42490a4323bade5129355fbe7c54b4f1:cuthbertlib/ensemble_kalman/filtering.py > "$tmpdir/base_filter.py"
python review/benchmark_update.py "$tmpdir/base_filter.py" --csv "$tmpdir/update.csv"
python review/benchmark_noise.py
```

The recorded benchmarks ran under `taskset -c 4` on one available CPU core on Linux x86-64 (Intel Xeon Platinum 8573C, Python 3.12, JAX 0.12.1). Use an available core ID for your machine or omit pinning. The shared host introduces timing variability.

## Complete stochastic update

[benchmark_update.py](benchmark_update.py) times one compiled `filter_update`, including conditional noise evaluation, the observation update and the predictive log score. Each column had five warmups and 100 measured calls in randomized order. Each call waits for both outputs. Units are **microseconds**. The key, states, observation and base matrices are dynamic JIT arguments. Compilation, ensemble propagation, gradients, localization, missing values and device communication are outside this benchmark.

- **Base** and **Fixed** both supply a fixed dense factor, before and after this change. They are the comparison for existing callers.
- **L** returns a state-dependent lower factor. **R** returns the equivalent conditional covariance. Both start from a precomputed base matrix and scale rows according to the forecast state. Comparing either callback to a fixed model includes the cost of evaluating a different model.
- **Shared** uses independent draws with one average covariance. **Member** uses independent draws with each member's conditional covariance.
- **QR shared** is an experiment. It concatenates the scaled member factors, calls `tria`, then feeds that factor to the fixed-factor update. Column signs are aligned for the seeded comparison. It is not an option on the proposed API.

There are N ensemble members and d observations. State size is `max(8, d)`. The observation function selects the first d coordinates. The benchmark compares states and scores for equivalent inputs and checks that both perturbation rules give the same one-step score. It rejects nonfinite outputs in these well-conditioned examples.

### Medians

| N | d | Update | Base | Fixed | L shared | R shared | L member | R member | QR shared |
|---:|---:|:---|---:|---:|---:|---:|---:|---:|---:|
| 128 | 1 | Observation | 65.6 | 67.7 | 71.5 | 68.5 | 69.0 | 76.0 | 67.3 |
| 128 | 8 | Observation | 87.9 | 86.5 | 109.4 | 101.2 | 112.5 | 137.8 | 104.3 |
| 256 | 32 | Observation | 273.3 | 280.1 | 712.3 | 354.1 | 781.6 | 1,369.5 | 1,550.1 |
| 64 | 128 | Observation | 740.7 | 727.4 | 4,282.0 | 1,119.4 | 4,314.8 | 7,234.5 | 22,935.4 |
| 64 | 128 | Subspace | 781.4 | 821.8 | 4,164.9 | 1,170.4 | 4,246.5 | 7,483.0 | 23,947.8 |

### 95th percentiles

| N | d | Update | Base | Fixed | L shared | R shared | L member | R member | QR shared |
|---:|---:|:---|---:|---:|---:|---:|---:|---:|---:|
| 128 | 1 | Observation | 183.3 | 257.8 | 192.9 | 199.4 | 206.1 | 266.9 | 186.3 |
| 128 | 8 | Observation | 451.3 | 338.4 | 659.6 | 229.6 | 331.1 | 434.6 | 267.5 |
| 256 | 32 | Observation | 555.0 | 538.3 | 1,046.5 | 630.5 | 1,176.3 | 1,838.2 | 2,039.2 |
| 64 | 128 | Observation | 1,149.4 | 1,080.4 | 6,113.9 | 1,624.0 | 5,927.2 | 9,412.9 | 27,429.3 |
| 64 | 128 | Subspace | 1,393.5 | 1,462.6 | 5,727.7 | 1,750.6 | 8,086.8 | 9,615.4 | 30,230.6 |

For fixed factors the five changes in median time ranged from -1.8% to +5.2%. A separate run with concurrent test activity gave -1.4% to +10.9%. Small changes should be interpreted against that variation. The fixed factor path bypasses the new Cholesky helper.

At N = 128 and d = 8, stacked QR took 104.3 µs versus 109.4 µs for averaging dense factor products. At N = 64 and d = 128, it took 5.4× as long. When the model already supplies a dense covariance, direct averaging avoids N individual factorizations in the shared update. Supplying the original factors is particularly useful for member-specific perturbations.

## Factor construction alone

[benchmark_noise.py](benchmark_noise.py) isolates just the shared factor. It checks all five reconstructions against a common covariance. `pmean` reduces factor products over a named `vmap`, `mean` reduces the materialized batch and `QR` uses scaled stacked factors. `roundtrip` starts with covariances, factors them individually, reconstructs them and factors their mean. `direct` starts with covariances and factors just their mean. Here the row label `shared` means a state-independent callback. It does not measure the existing direct array path. A compiler can hoist work out of a constant callback.

```text
0.12.1 cpu float32, median microseconds
input N d pmean mean QR roundtrip direct
shared 128 1 7.47 7.41 7.81 7.57 7.64
shared 128 8 23.21 23.49 17.88 24.00 8.58
shared 256 32 29.71 28.44 1280.36 31.93 24.09
shared 64 128 172.79 153.54 23267.71 312.71 119.07
varying 128 1 9.43 9.37 8.88 31.37 9.45
varying 128 8 30.26 37.33 32.68 69.54 33.13
varying 256 32 375.86 395.01 1170.76 1144.24 130.30
varying 64 128 3505.49 3358.28 22980.64 9021.87 427.68
```

These are medians of 30 synchronized calls after three warmups. The microbenchmark does not measure communication on a sharded ensemble. Its `pmean` is a reduction over members of a named `vmap`, with no new `pmap`.

## Numerical checks

Both EnKF test directories passed, 139 tests in total. The [float64 audit](audit_enkf.py) compares four forecast members against the existing square-root Kalman update. It uses `tria` on the forecast deviations for the prior factor and on scaled, concatenated member factors for the observation noise. It reuses the same random draws and aligns column signs when necessary. A multi-step check also compares the two callback representations through `build_filter` using the same random key for each perturbation rule and differentiates the cumulative score through earlier conditional draws. Checks use absolute and relative tolerances of 1e-10.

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
public scan, individual=False                0.00e+00
public scan, individual=True                 1.11e-16
gradient through conditional draws           1.48e-10
```

## Open numerical questions

[edge_cases.py](edge_cases.py) is a separate diagnostic. It demonstrates limitations of the draft. Its outputs are not expected behavior for a regression test.

1. In float32, forming `L @ L.T` can round away a small positive variance, even when the original factors are nonsingular and the innovation is well conditioned. Stacked QR stays finite here. This is the motivation for retaining a factor-based reduction despite its cost at large d.
2. In member-specific covariance mode, a positive definite mean is insufficient. Each dense conditional covariance currently goes through Cholesky. One zero-variance member can produce NaNs while the predictive score remains finite. Supplying the conditional factors avoids those individual decompositions.
3. With three observations, the subspace update silently treats a two-entry diagonal and a four-entry diagonal like the three-entry diagonal below. The EnKF can check callback shapes during tracing before passing them to the missing-data helper.

```text
0.12.1 cpu float32
factor callback finite states False score nan
stacked QR finite states True score -2.698411
covariance per member False first member [0.36980003 1.0779066 ] score -3.5366473
covariance per member True first member [nan nan] score -3.5366473
cholesky per member False first member [0.36980003 1.0779066 ] score -3.5366473
cholesky per member True first member [-0.0657571  1.4512415] score -3.5366473
[1.0, 2.0] score -4.9953203
[1.0, 2.0, 2.0] score -4.9953203
[1.0, 2.0, 2.0, 999.0] score -4.9953203
```
