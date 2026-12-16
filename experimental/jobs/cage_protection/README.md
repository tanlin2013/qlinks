# Local caging, protection and quantum codes

Run from a checkout of qlinks. The experiments reconstruct the sectors and operators from source.
They need no manuscript files and use the standard notebook image. The launcher mounts this
checkout over the installed source and starts a detached container. Keep the checkout unchanged
while it runs. Use a dedicated worktree if you plan to edit the code.

```bash
# Quick end-to-end validation on the host
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python experimental/jobs/run_cage_protection.py --profile smoke

# Full server run
QLINKS_NUM_THREADS=1 QLINKS_DOCKER_MEMORY_LIMIT=32g \
  scripts/docker/docker_run_evidence_job.sh cage_protection --profile server
```

The memory limit is an example cap. The server peak remains unmeasured. Allow headroom for millions of configurations,
several simultaneous sparse matrix copies and exponential-action work arrays. The large strip jobs
inspect host and cgroup memory and report resource limits separately from empty kernels.
The most demanding stages run sequentially. A machine with more memory can use a higher cap.
Set `QLINKS_DOCKER_DRY_RUN=1` to inspect the resolved command. The launcher prints the
container name, log command and host output location. Follow progress with `docker logs -f NAME`.
After it stops, `docker inspect -f '{{.State.ExitCode}}' NAME` should print zero.
A zero exit code only indicates that the selected computations finished. Read the manifest for
resource limits, review flags and omitted stages.

Return the single timestamped archive `experimental/data/evidence_jobs/cage_protection_*.tar.gz`
printed for this run. A custom `QLINKS_DATA_DIR` replaces `experimental/data`.
The directory beside it contains the same tables and plots. A failed scientific stage leaves
a traceback in the manifest and the process exits nonzero after the independent stages run.
An interrupted or killed process can leave an unfinished directory without an archive.
Repeat the launcher with a fresh timestamp and `--only` followed by the required stage names.
For example, append `--only strips strip_dynamics` to repeat the strip studies.
Use `--stage compute` to skip figures. To regenerate figures from a completed directory, run
`python experimental/jobs/cage_protection/plot.py DIRECTORY`.

## Experiments

| Stage | Smoke scope | Server additions |
| --- | --- | --- |
| spin_kl | Explicit L=6 path and ring, four-rung L=9 path | Explicit L=8,10,12, reduced products through 64, central and quarter fillings |
| dimer_codes | Square and honeycomb 4×4, flagged erasure, four unknown-location spans, ninth square mode | Same complete small sectors |
| obstruction | All four native single and multiple targets, two cutoffs, complex rotations, exact witnesses | Four cutoffs from 1e-8 to 1e-11 |
| spin_dynamics | L=4 preparation, monitoring, fillings and boundaries, exchange-off mode sum through 1024 | L=6 paths and rings, L=8 ring at one plus spin, higher rates |
| dimer_dynamics | Full 4×4 sectors, pulse and continuing noise to t=20, phase and link drives at two rates | Intermediate rates, displaced links, flips, bright noise, invisible controls and a second monitor |
| logical_dynamics | Four qubit probes after a pulse to t=0.25 | Probe tomography to t=10 and 20 |
| strips | 4×4 products and exact ranks | Full square Z=L and all honeycomb shells through L=12, square products through L=20, separate honeycomb cut (1,1) |
| strip_dynamics | Full density, continuous-time trajectories and first-click bounds on four vertical translates at 4×4 | Square 8×4 and separate honeycomb 8×4 trajectories, square 12×4 sparse bounds |

On the square, the strip experiment reflects the 4×4 patch to wrap the short direction and
uses a uniform mixture of four vertical translates. The 4×4 population experiment uses
eight targets. These observables have different normalizations. At fixed honeycomb winding
(-2,0) the cut counts are (1,L/2). The other search fixes (1,1), so its winding is (-2,2-L).
A dark state in this second sector cannot establish the persistence of the first family.
All scaling comparisons fix the width.

## Checking the obstruction dimension

A small closure residual establishes invariance to numerical precision. It does
not establish maximality. In particular, long sequences of leakage nullspaces
and adjoint powers can amplify roundoff and agree on the wrong dimension.
For earlier runs with algorithm `no_inflow_dark_deflation_fixed_point_v2`,
retain the integer dark bounds and repeat the four small targets with
`--profile server --only obstruction`. Other stages can be reused.

The forward calculation resolves the Hamiltonian inside the no-inflow space.
It locks a candidate block only after checking the jumps and the no-click
generator G in the original sector. The remaining iteration still allows
states that are invariant under G without being invariant under H.
The independent adjoint calculation includes the original generators and
short propagators exp(t G†). Each propagator preserves every G†-invariant
space by Cayley–Hamilton.

The exact check uses T = 10H and C = √2 J. It generates the adjoint span
of the signed target columns under Cᵀ and 20 G† = 2iT − 5 CᵀC modulo 65537
with i mapped to 256. This gives a lower bound on its complex dimension.
On the square, integer elimination checks that the target and the T-orbit
of its single bright direction form a closed upper bound. On the honeycomb,
the complement of the certified dark spectators supplies the upper bound.
The job fails if the bounds differ or if either numerical dimension disagrees.
The generic floating-point diagnostic alone does not provide this exact proof.

## Reading the evidence

- `manifest.json` records the source revision and hashes, command, runtime, seeds, tolerances,
  solver settings, stage status and checksums. Peak RSS is cumulative for this process.
  `operators.jsonl` records the local conventions, support, exterior and target checks.
- `kl_codes.npz` stores basis maps, columns, integer tables and complementary outputs.
  Use NumPy with `allow_pickle=False`. Match `kl_pairs.csv` to `kl_summary.csv` by group.
  The latter identifies the flag or boundary, worst pairs and independent basis-rotation check.
  Products use a common reached basis before any compression. Known erasures are resolved
  per flag. Fixed-output reset products generate every erased-region matrix unit, including
  zero contributions. No cross-flag products enter. Both absolute traceless norms must be
  below 1e-10. A failed word pair excludes only that encoding unless the rank test rules
  out every pair in the stated span.
- `kl_scaling.csv` distinguishes translated products, complete shell tests, resource limits and
  empty kernels. `rank_log.csv` records integer ranks, forced-column counts and hashes.
  Restrict only the input columns of the kinetic matrix. All output rows enter the rank.
- `kl_channels.csv` reports trace preservation, diagonal trace distance, off-diagonal trace
  norm and bounds on the full diamond norm against replacement by the complementary output
  on I/2. The environment array axes are logical input row, logical input column, environment
  row and environment column. On the square translates the rank-one Kraus certificate implies
  entanglement breaking and an upper bound of 1/2 on decoded Bell overlap.
- `obstructions.csv` compares the direct no-inflow calculation, adjoint span and energy
  blocks. `witnesses.npz` includes integer W, pivot rows, 10H, sqrt(2)J and spectators.
  `exact_lower_bound` counts dark spectators. `exact_obstruction_dimension` also
  counts the remaining invariant directions, which can carry nonzero jumps.
  For the four native 4×4 targets the numerical ranks must agree with both
  bounds on adjoint reachability described above. A positive obstruction
  excludes global attraction even when the pulse recovers some population.
- `passive.csv`, `ongoing_noise.csv`, `active.csv`, `link_potential.csv` and the spin tables
  track unconditioned populations. Pulse recovery divides by initial loss. Driven loss
  divides by the loss for the same drive at zero monitoring when nonzero.
  `logical_recovery.csv` separates population, code probability and unconditional Bell
  overlap. The decoder sends leakage to an orthogonal erasure flag.
- In `strip_dynamics.csv`, independent Poisson kicks I-2Q at rate κ/4 realize κD[Q] exactly.
  Samples use continuous event times, sparse exponential actions and a Student 95% interval.
  A separate no-click calculation bounds the **unconditional** loss. With p the probability
  of at least one click, the no-click target weight gives a lower bound on population.
  A first click leaves zero target weight. The subsequent unconditional evolution obeys
  dF/dt ≤ 2 ε ‖V‖ √F, so omitted return is at most p min(1,(ε t ‖V‖)²).
  The interval excludes floating-point error. At 12×4 this bound replaces trajectory
  sampling. No density matrix is built at that size.

## Spin-one preparation under deformation

The opt-in `spin_preparation_deformation` stage studies one staggered tower ray
per full magnetization sector, with four fixed unit-rate jumps per oriented
bond. Compatible arms change the real exchange and site anisotropy, and add
either sign of oriented imaginary distance-two exchange. A sustained local
gradient provides the incompatible control. Exact rank, target invariance and
finite-time population have separate columns in the returned data.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python experimental/jobs/run_cage_protection.py --profile smoke --stage all --only spin_preparation_deformation

QLINKS_NUM_THREADS=1 QLINKS_DOCKER_MEMORY_LIMIT=32g \
  scripts/docker/docker_run_evidence_job.sh cage_protection --profile server --stage all --only spin_preparation_deformation
```

| Calculation | Smoke | Server |
| --- | --- | --- |
| Fixed controls and native modular ranks | Open and periodic L=4, n=1,2, and the L=6 central ring. | All rungs on open L=3–6 and even rings L=4,6. All L=8 rungs have static checks, with rank tests at n=0,1,4,7,8. Both boundaries at n=1 through L=16. |
| Preparation and recovery | L=4 curves and worst-case adjoint projector. Two-time near-polarized exact-density checks at L=12,14. | Central preparation through L=8 with baseline and compatible arms. A selected central potential-defect recovery runs through L=12. Near-polarized preparation reaches L=14 and post-error recovery reaches L=12. |
| Driven monitoring | L=4 central ring, including exchange-off calibrations | Central L=4,6,8 including an open L=6 control. Near-polarized rings through L=14. |
| Large central rings at finite drive | L=4 exact-density comparison | L=10,12,14, full sector M=0. Both probes, joint monitors at κ=8, matched unitary baseline, ε=0.05, times 0, 0.5 and 1. |

For central L=8, dissipative curves use seeded quantum trajectories with separate
sampling and time-integration diagnostics. For the central rings at L=10 and 12,
`spin_central_recovery.csv` follows the normalized potential-defect source under
the physical baseline Hamiltonian and all four jump channels with 32 seeded
trajectories through time 5. The complete grid through time 20 ends at L=8.
For the continuing-drive bounds on larger central rings, only a
few sparse operators and wave functions are needed. The no-click target overlap
and an upper bound on return after the first click enclose the **unconditional**
loss. These intervals are deterministic up to floating-point accuracy. The
14-site central sector contains 616,227 states. In the separate n=1 sequence the
14-site sector contains 105 states and supports exact density evolution.

The small-sector adjoint calculation reduces integer-scaled jump words modulo
65537. A full rank certifies attraction when the target is invariant. Lower
ranks retain separate bounds or integer witnesses. For central L=10–14 a
second construction verifies that a comparator in the binary jump algebra sends
the staggered tower, after its sign change, to one sorted word. Adjacent swaps
reach all binary words. Each remaining qutrit word has a recorded path of
zero transport and pair removal whose reversal uses adjoints with a unique
preimage. This certifies the full span without a quadratic elimination table.

Inspect `manifest.json`, `spin_case_status.csv` and `spin_run_summary.json` for
completed sizes, limited cases, numerical failures and rank bounds. The archive
contains the control hashes and coupling orientations in `spin_deformations.json`,
the keyed states and rank witnesses in `spin_witnesses.npz`, raw trace tables,
and the PDF and PNG figures. Each PDF includes the additional size and arm
panels. The PNG is its first page. Regenerate all three from a saved directory.

```bash
python -m experimental.jobs.cage_protection.spin_deformation_plots /path/to/run
# From the extracted archive
python /path/to/run/spin_deformation_plots.py /path/to/run
```

If the manifest lists only failed continuing-monitoring cases, pass the saved run
directory to retry those cases. Set `run_id` to the name of that directory and
use the same checkout and data mount with the updated source. The launcher
chooses a fresh output directory.

```bash
QLINKS_NUM_THREADS=1 QLINKS_DOCKER_MEMORY_LIMIT=32g \
  scripts/docker/docker_run_evidence_job.sh cage_protection \
  --source-data-dir "experimental/data/evidence_jobs/${run_id}"
```

The retry verifies the saved file hashes, replaces partial traces for the failed
sectors, and regenerates the figures. Its manifest identifies the original run
and the revision that computed the replacements.

Each Git worktree has its own default data directory. When running updated code
from another checkout, set `QLINKS_DATA_DIR` to the original checkout's absolute
`experimental/data` path. The launcher checks for the source manifest on that
mount before starting Docker and writes the new archive on the same mount.
