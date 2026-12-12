# The Variance Cost of Replaying Neighbor Samples Across Graph Snapshots

This artifact computes how often exactly the same fixed-size batch of neighbor IDs can be returned from two graph snapshots while minimizing variance in a sampled change. Both snapshots preserve uniform sampling without replacement. Three histograms count batch scores in the old neighbor set, the new neighbor set and their intersection.

## Getting started

Use Python 3.11 or later. Linux with Bash and process forking is required for the full parallel timing benchmark. The reference experiment used Python 3.12.3, NumPy 2.5.4 and SciPy 1.18.1 on an Intel Xeon w9-3475X. The scripts also run with the versions allowed by `requirements.txt`; endpoint integers are suitable for exact comparisons.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -B artifact/histograms.py --self-test
```

This self-test uses constructed neighborhoods and checks 360 variance comparisons. To reproduce the reported experiments, run the command below from the repository root. It fetches six official input archives, checks their SHA-256 digests and writes new measurements to a fresh directory under `artifact/rerun.*`.

```bash
bash reproduce.sh
```

Individual commands, seeds, sample sizes and output filenames are in [reproduce.sh](reproduce.sh). To obtain only the inputs, run `python fetch_inputs.py`. The offline check is `python fetch_inputs.py --verify-only`. Both default to `artifact/inputs` and accept `--dest` to select another directory. See [input provenance and attribution](DATA.md).

## Experiments and reference outputs

| Experiment | Program under `artifact/` | Reference results under `artifact/` |
| --- | --- | --- |
| Independent, shared-priority and common-count samplers | `experiment.py` | `results/samplers/` |
| Explicit optimization over labeled batches | `frontier.py` | `results/frontier_rows.csv`, `results/frontier_counts.json` |
| Histogram reduction and population of exact endpoints | `histograms.py` | `results/hist/` |
| Sampling a labeled batch pair on the minimum-variance face | `replay_sampler.py` | `results/replay/` |
| Frozen activity scores from a logistic model | `learned_feature.py` | `results/learned/` |
| Process-parallel endpoint compilation | `parallel_audit.py` | `results/parallel.json` |
| Bounded-support three-way change decisions | `revision/change_decision.py` | `revision/decision_results/` |
| Successive changes across four and eight windows | `revision/temporal_windows.py` | `revision/temporal_results/` |

The histogram census contains 9,774 records for 4,887 anchor–fanout pairs under two feature encodings. Its exact integer numerators and denominators preserve small endpoint differences that may disappear after rounding. The 710 numerical comparisons are in `results/hist/comparisons.csv`. A new Linux parallel run checks a digest of the exact endpoint fields against this census. Wall times depend on the host and load. Multiple optimum couplings can attain the same variance with different replay probabilities above the specified floor.

The successive-update census contains one record per eligible anchor, fanout, window width and boundary. Transition means and their denominators are in `revision/temporal_results/transitions.csv`. The pooled change-decision comparison uses the `group=replayable`, `truth=all`, `dataset=pooled` rows in `revision/decision_results/summary.csv`.

Reference outputs use source vertex IDs as case labels. Whole-network event lists are obtained from SNAP. The sampling replay program generates its per-neighbor inclusion diagnostics locally because those diagnostics enumerate the actual neighbors of the selected anchors. The reference bundle supplies the outcome histograms and aggregate inclusion error for those cases.

## Revision checks

The full-cohort direction audit evaluates every changed vertex at fanout two. Its integer outcome masses determine both endpoint accuracies and neutral prediction rates. The metadata compare 1,192 endpoint observations with the earlier labeled-batch LP. Filter the summary to `group=replayable` for the 1,042-vertex census.

```bash
cd artifact
python -B revision/endpoint_decision.py --data-dir inputs --reference revision/decision_results/per_anchor.csv --out-dir rerun.endpoints
python -B revision/temporal_paired.py --cases revision/temporal_results/cases.csv --out rerun.endpoints/paired_first_email.json
cd ..
```

The paired temporal summary compares the same 525 Email-Eu sources and reports exact rational mean and median differences and the joint directions of change. Reference files are under `artifact/revision/endpoint_results/` and `artifact/revision/temporal_results/paired_first_email.json`.

## Rebuilding the figures

The plotting programs read the archived reference tables. From the repository root, use the following commands to regenerate the seven vector figures into `figures/`. The plots require no downloads.

```bash
python -B figures/plot_case.py
python -B figures/plot_method.py
python -B figures/plot_experiments.py
python -B figures/plot_replay.py
python -B figures/plot_temporal.py
```

[MANIFEST.sha256](MANIFEST.sha256) records the distributed source and reference files. On Linux, run `sha256sum -c MANIFEST.sha256` from the root to verify them. Input archive checksums are recorded separately in [inputs.sha256](artifact/results/inputs.sha256).


## Numerical feasibility checks

The endpoint sweeps and the one-shared-score interior case use exact integer or rational arithmetic before converting the returned values to floats. Other interior cases use a scaled LP. The implementation checks all row and column marginals, tagged capacities, and the requested positive floor with a relative tolerance of 1e-7, and checks the objective against the exact variance endpoints. It raises an exception if these checks fail. This is a numerical feasibility check, with numerical objective accuracy.

Run from the artifact directory.

```bash
python -B revision/numerical_validation.py --data-dir inputs --results-dir results/hist --out rerun.numerical/checks.json
```

The regression covers 360 synthetic grid values, 710 explicit batch comparisons, 180 larger archived grid values, dictionary insertion order, small-probability rational oracles, and six small positive requirements for MathOverflow vertex 3684. The server replay of 9,774 integer endpoint records matched the reference exactly. The successive-window rerun differed by at most 6.40e-14 in variance over 20,557 observations. Reference reports are in `revision/numerical_results/` under the artifact directory.

## Matched replay, ties and window transfer

The tkde-v006 and tkde-v008 references point to the same experiment revision. The manuscript layout changed between them. The original timing blocks in `artifact/results/parallel.json` measure offline endpoint computation before the added integer-input checks. No per-draw timing is claimed for the proposed joint sampler.

Run the following commands from `artifact/` after fetching the inputs. The count comparison rebuilds the three median-split graphs. The sign and transfer checks read the archived tables directly. The final command checks the entire fanout-eight grid and can take several minutes.

~~~bash
python -B revision/count_comparison.py --data-dir inputs --out-dir rerun.count
python -B revision/decision_audit.py --out-dir rerun.audit
python -B revision/numerical_validation.py --data-dir inputs --results-dir results/hist --out rerun.numeric/checks.json
python -B revision/fanout8_checks.py --data-dir inputs --out rerun.numeric/fanout8.json
~~~

| Question | Reference files under `artifact/revision/` | Unit and interpretation |
| --- | --- | --- |
| How much can ordering improve on coordinated counts? | `count_results/summary.csv`, `per_anchor.csv` and `metadata.json` in that directory | Same 1,042 changed, replayable vertices, maximum replay and capped degree, fanout two. Exact count variances are checked by a second covariance calculation, with explicit labeled checks on 109 small cases. |
| What happens to one-draw decisions? | `audit_results/direction.csv` and `audit_results/checks.json` | Log-bin degree, fanout two. The two endpoints cover all 2,152 changed vertices, including 1,042 that permit replay. Half-ceiling tie probabilities are compared with 596 archived batch LPs. |
| What if the fine-window free probability is carried to the coarse windows? | `audit_results/transfer.csv` | 2,738 matched source–boundary pairs. Only 1,087 have a positive fine-window rate. The new absolute floor is infeasible, costly or free. Sources can recur. |
| Which targets actually use a numerical LP? | `numerical_results/checks_v006.json` and `numerical_results/fanout8_v006.json` | The solver reports its branch. Of 710 small and 180 larger points, 55 in each set require the general score LP. The 2,802 additional grid points test feasibility and shape. |
| What changes when both solvers are rerun? | `numerical_results/rerun_v006.json` | `verify_rerun.py` compares fresh tables with the original archived references. See `reproduce.sh` for its input directories. |

For the matched comparison the reduction is 100 times one minus the optimal variance divided by the count variance, evaluated separately per vertex before taking the median. Five zero denominators are excluded. For sign errors we separately exclude five vertices with zero true change. Only two vertices belong to both exclusion sets. The unbinned log-degree sampler experiment used a different cohort and is reported separately.

The current solver normalizes integer features and histogram keys and counts to Python integers. It centers score differences using integer numerators before floating-point conversion. Tests cover NumPy integer inputs, common score translations and small rational replay floors. The old `checks.json` and `server_verification.json` document earlier runs. The new checks used Python 3.11.14, NumPy 2.4.0 and SciPy 1.17.1. Small numerical differences between environments are expected.
