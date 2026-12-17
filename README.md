# The Variance Cost of Shared Neighbor Prefixes Across Graph Snapshots

This branch contains the code and derived measurements for the shared-prefix study. The default branch holds an earlier, separate experiment.

~~~sh
git clone --single-branch --branch shared-prefixes-v001 https://github.com/LiCHOLjq/neighbor-replay-variance.git shared-prefixes
cd shared-prefixes
~~~

Use `sha256sum -c SHA256SUMS.txt` on a fresh checkout to verify the distributed files. See the instructions below for offline checks and a full run.

This directory contains the computations and observations for *The Variance Cost of Shared Neighbor Prefixes Across Graph Snapshots*. Run commands here. Keep an unmodified copy for comparison because the replication scripts replace generated files under `results/` and `figures/`.

## Check the supplied observations offline

Python 3.11 or 3.12 with NumPy, SciPy and Matplotlib can read the supplied results. The first command recomputes summary statistics from retained observations and checks internal consistency. It reads the saved network screen and solver diagnostics. Regenerating those two inputs requires the original data. The second renders all four vector figures and reports the native event contrasts. Neither command needs network access, a trained model or a GPU. To generate separate production artwork in EPS format, use `python -B figures.py --eps`.

```sh
python -B report.py
python -B figures.py
```

The report checks the replay settings, exact fractions, objective identities, target selection, timing contrasts, two-layer distributions and native event counts. It also checks that the service and downstream records refer to the same bytes in `plans.json`. It reads the stored validation diagnostics. Run the experiments below to solve the optimization problems again. Leave Python assertions enabled throughout.

For the demand and timing breakdowns, `python -B demand.py` regenerates `results/demand.json` from the saved fractions and `python -B floor_response.py` checks all saved timing blocks without rerunning the benchmark. The report also checks the saved per-vertex length comparisons. Re-solving the matched-floor problems with `python -B length_effect.py` requires the three input files below.

## Working with the released labels

The saved measurements can be checked offline. Target indices and per-vertex statistics remain available for joining tables. The full and half plans use negative local ranks for the neighbors of each target, retaining the order, scores and overlap between snapshots. In the downstream records, negative root labels distinguish the selected neighbors within a target. These labels do not identify vertices across targets. The values are designed for reproducibility and do not provide a guarantee of anonymity. The release excludes the original contact lists and event streams.

To reconstruct the identifiers required for an input-dependent replay, work in a **separate private copy** of the unchanged release. Install NumPy and SciPy first. Run the following commands before replacing any result file.

```sh
python -B download.py
python -B restore_ids.py --data inputs
python -B report.py
```

The restoration script verifies all three inputs and requires byte-exact recovery of the six original JSON files. It saves a local backup of the released records before writing the reconstructed files. Keep downloads and reconstructed records private. Restoring IDs is unnecessary for the offline summary or for an entirely new run that rebuilds plans with `joint.py` and regenerates all dependent results. New runs can change timings and solver tie choices.

Source credits for CollegeMsg follow Panzarasa, Opsahl and Carley (2009). Email-Eu and the MathOverflow answer-to-question stream are described by Paranjape, Benson and Leskovec (2017). Data access and reuse conditions are determined by the original providers linked below. This distribution includes derived measurements, replication software and the authors’ figures. It grants no rights to the underlying third-party datasets.

## Inputs

The [Stanford Network Analysis Project](https://snap.stanford.edu/data/) distributes the three temporal edge streams separately. The input files retain their original gzip encoding. The downloader checks the SHA-256 digests pinned in `twolayer.py`. It leaves existing files intact and raises an error on a mismatch. If a file changes upstream, use a copy with the listed digest to reproduce this dataset version.

| Data | File under `inputs/` | SHA-256 |
| --- | --- | --- |
| [CollegeMsg](https://snap.stanford.edu/data/CollegeMsg.html) | `CollegeMsg.txt.gz` | `50ae2d98ed3bad9ddb18dbd495a89e5e10cfb8f7e86932827db29fc41b41f9fa` |
| [Email-Eu, complete network](https://snap.stanford.edu/data/email-Eu-core-temporal.html) | `email-Eu-core-temporal.txt.gz` | `f6cc93249978e59d1aba111b55ea10ec553917419a3be1210012b5db3580efa6` |
| [MathOverflow, answer to question](https://snap.stanford.edu/data/sx-mathoverflow.html) | `sx-mathoverflow-a2q.txt.gz` | `1e160dcd3e685f7467f4869451899bae0299016080ae994895a900b57812ca78` |

```sh
python -B download.py
```

If all three files are already present, `python -B download.py --offline` checks the local copies only. Both graph readers check these digests again. They discard self-loops, partition at the median timestamp of the remaining events, assign ties to the second snapshot and collapse duplicate edges within each half.

## Recompute the study

The recorded compute environment used a Linux x86-64 CPU, Python 3.12.16, NumPy 2.5.5 and SciPy 1.18.1. The figures used Matplotlib 3.10.9. A minimal example for a POSIX shell with Python 3.12 and the three downloaded inputs follows. The six process workers apply to the frontier and weight computations. The service benchmark runs on one thread. Its measured times and traced allocations depend on the machine, interpreter and system load.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install numpy==2.5.5 scipy==1.18.1 matplotlib==3.10.9
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -B download.py --offline
python -B joint.py --workers 6
python -B controls.py
python -B projection.py
python -B validate.py
python -B check_theory.py > results/theory.json
python -B serve.py --plans results/plans.json --out results/service.json
python -B twolayer.py
python -B weights.py --workers 6 --verify
python -B service_extension.py
python -B demand.py
python -B length_effect.py
python -B floor_response.py --run
python -B revision_audit.py
python -B report.py
python -B figures.py
```

After restoring the original identifiers in a private working copy, repeat only the local CPU benchmark from the supplied plans by running the `serve.py` command with a different output name such as `results/repeat.json`. The two-layer audit also needs all three input streams. A new frontier run changes plan construction times and hence the plan digest. After a new run regenerate all downstream outputs including the extensions before running `report.py`. Multiple optimal plans can have the same local objective and replay rate. Solver tie choices can affect later nonlinear measurements. Use the supplied plans for a direct comparison of downstream behavior.

## Results and definitions

* **Frontiers.** `joint.py` produces `results/frontiers.csv` and `results/plans.json`. The CSV has 1,517 combinations of graph, vertex, direction, score and fanouts. Five pairs of relative floors per combination give 7,585 rows. Each relative floor multiplies its own attainable replay probability. The primary panel contains all 1,198 changed incoming neighborhoods with at least two common IDs. It uses fanouts 1 and 2 and the integer part of the base-two logarithm of one plus old in-degree. The capped score is old degree clipped at 31. The outgoing pilot uses old out-degree. Each score is frozen across the two snapshots.
* **Objectives.** `first` and `second` are separately minimized variances at unit weight. Their sum is `sep`. The shared minimum is `joint` and its excess is `gap`. The report prints the count of strict excesses in the column headed `gap`. It divides the sum of excesses by the sum of separate minima to compute pooled percentages. At zero or ceiling floors, the solver checks integral primal and dual certificates and writes the exact rational excess. Half-floor rows use a numerical threshold of 1e-8 for strict excess. Cell counts refer to the Cartesian support before pruning. The histogram time repeats across the five rows for each case.
* **Reference policies.** `controls.py` writes `results/controls.csv` with independent and shared-priority variances. These policies have their own replay rates. `projection.py` writes `results/projection.csv` for the best fixed injection at the replay ceilings. The scripts also enumerate small cases, respectively those with union size at most six and larger degree at most five.
* **Independent checks.** `validate.py` writes `results/validation.json`. It verifies 4,792 separate endpoint values by sorted residual matching and solves 1,590 labeled linear programs on the 106 primary cases with larger degree at most seven. `check_theory.py` checks 963 small instances of the reduction and solves 11 labeled permutation problems for the two examples. Its JSON output goes to standard output.
* **Local service.** The plan file stores one sparse plan per policy and target, with separate entries for fanouts 1 and 2. The panel takes the first 16 eligible vertices per graph by ascending SHA-256 of `913|dataset|node` among cases with larger degree at most 16. `serve.py` writes per-request errors, timing blocks, memory diagnostics and summaries to `results/service.json`. The default seed is 241228. Each of 16 blocks contains 256 draws per target and policy. A draw serves four requests. The output error column is the mean absolute deviation of sampled scalar means from exhaustive single-request means. Memory tracing measures the sampler index and additional online peak separately. It excludes the shared inputs and does not measure process resident memory. The break-even estimate divides the sum of recorded plan construction times and the difference in index preparation times by the observed saving per draw. It assumes a stable panel with equal reuse across targets.
* **Two-layer inference.** `twolayer.py` writes `results/twolayer.json`. It builds exact rational output distributions, then serializes statistics as floating-point numbers. Of 48 targets, 29 have a common downstream root, eight have different downstream roots and 11 lack a root in at least one snapshot. There are 296 marginal comparisons across the 37 retained targets, two roles, two schedules and two snapshots. The 116 paired variance comparisons use only the 29 common-root cases. In this audit, “separate” means a distinct exploration per request with shared orders. In the local service benchmark, “separate” means two independently sampled fanout plans.

## Additional analyses

* **Workload sensitivity.** `weights.py` re-solves both separate and joint objectives at full replay. Rows of `results/weights.csv` contain separate minima and unnormalized joint values at integer weights (4,1), (1,1), (1,4) as exact fractions. The means in the manuscript divide each objective by the sum of its weights. `python -B weights.py --summary` reports per-request costs and counts strict inequalities between the sum of the extreme minima and five times the equal-weight minimum. With `--verify`, `validate.py` provides an independent labeled formulation for the two extra ratios on 106 neighborhoods and saves diagnostics in `results/weight_checks.json`.
* **Demand and retuning (Table 5).** `demand.py` combines the exact costs with the larger degree of each neighborhood. It uses a fixed set of 1,198 vertices throughout. In each group the percentage penalty for keeping one plan is 100 times the sum of 5 J11 − J41 − J14 divided by the sum of J41 + J14. This compares equally frequent demand mixes with per-mix retuning. A strict case has positive numerator. Three zero-cost cases remain in the pooled sums. The optional conditional median uses strict cases only. For each vertex, the difference between the midpoint gap and the mean of the endpoint gaps equals the numerator divided by 10.
* **Length and replay floors (Section 7.4).** `length_effect.py` reconstructs independent sampling, the best fixed injection and the two optimized endpoints. It also minimizes singleton variance at each vertex's absolute length-two ceiling. For a common score with multiplicity c in the intersection, at most c/max(a,b) can be reserved for exact singleton replay at that score. The program reserves the required total mass on such arcs and allows unrestricted residual matches. Any feasible ID coupling can mark this amount of its replay mass. Conversely, distributing the marked mass uniformly over the corresponding common IDs and filling the residual score cells in proportion to the remaining ID marginals preserves uniformity. Additional replay is allowed. The script verifies rational primal and dual values, then compares the result with the general marked transport. `results/length_effect.json` retains the per-vertex fractions and ratios of means. The with-replacement reference only measures the finite-population correction.
* **Width sensitivity (Table 7).** `floor_response.py --run` repeats the four-arm online measurements at widths 16, 64 and 128 without rebuilding plans. It reuses the targets, seed, block order and per-arm random streams from `service_extension.py`. Each width uses its own frozen operator. All blocks reproduce the original hit counts. `results/floor_response.json` includes the raw repeat blocks and the summaries for all four sessions. The original blocks are in `results/service_extension.json`. The two policy columns are changes in mean times. For the paired contrast, compute 100 times the half/full latency ratio for Joint minus 100 times that ratio for Separate within each block. The 95% pointwise interval uses the mean and standard error of these 16 contrasts with 15 degrees of freedom. Widths share requests and should not be treated as independent target samples. For a fresh run that preserves the recorded file, use `python -B floor_response.py --run --file results/repeat_widths.json`.
* **Service follow-up.** `service_extension.py` reads the original plans, timings and reference optima. It computes simultaneous nesting probabilities using exact fractions on the reconstructed mass grids, counts token-path cells before and after masking, and repeats full-ceiling plan construction in twelve balanced passes. It compares the original full-ceiling samplers with new half-ceiling samplers, interleaving the four arms in 16 randomized blocks. The new half-ceiling solver uses sorted IDs and checks its objectives against the primary panel. `results/service_extension.json` contains the new plans, block times and paired contrasts. Times vary between sessions. To preserve the supplied measurements, pass `--out results/service_repeat.json`.
* **Panel audit.** `revision_audit.py` reads the source networks and saved outputs. It writes `results/revision_audit.json` with the selection counts, distinctness checks, support bounds, degree comparisons, workload-independent costs, paired diagnostics and reference probabilities. The two-sided sign calculation drops ties and uses independent fair signs as a descriptive reference. The file also gives Bonferroni-adjusted values for four contrasts. Targets can share vertices, and schedules reuse targets. These probabilities do not establish a sampling distribution for other networks. The covariance diagnostics use the rational conditional output means at the 29 common-root targets for both schedules.
* **Offline report.** The extended `report.py` checks the saved fractions, block contrasts, plan identities, exact nesting calculation and native flags. It reads rather than reruns the input-level screen and validation programs. The two original reports of full-ceiling online time and the later interleaved measurements come from separate sessions.

## Archived native checks

See [the archived protocol](native_protocol.md) for model training, selection, the illustrative tolerance and the scope of the follow-up. Two small inputs preserve observations from earlier native sampling experiments. They support reanalysis of the reported counts and intervals. The commands above leave both files unchanged. Training, checkpoints and the original native sampling runs are outside this supplement.

* `results/motif.json` contains 1,024 draws per configuration on the four-vertex example. Each record gives the fanouts, seed vertices, disjoint flag and number of zero and one outputs. Vertex 0 is the target and vertex 1 is its upstream neighbor.
* `results/native_flags.npz` stores 12 Cora root IDs in `roots` and the binary event array `native`. Its five axes index fanouts ([8, 2], [2, 8]), companion policy (uniform, neighbor-enriched), root, replicate (4,096 per root) and mode (singleton, merged). The frozen model used seed 107. A flag records an absolute difference above 0.05 in any class probability relative to the full-graph prediction. The uniform policy samples 31 companions. The enriched policy draws one compulsory neighbor and 30 other distinct vertices. For each contrast, the report averages paired flag differences over the fixed roots and 128 replicates within each of 32 consecutive blocks. It reports a pointwise 95% Student interval across the 32 means in percentage points. This interval describes Monte Carlo uncertainty for these roots.
