# Archived Cora fidelity experiment

The included observations come from an exploratory follow-up on a fixed graph, model and panel. Running `python -B report.py` reanalyzes the binary outcomes. The supplement omits the training checkpoint and the native execution environment. The following details describe how the observations were generated.

## Graph and frozen predictor

The LINQS Cora content file defined the vertex order and 1,433 bag-of-words features per vertex. Each feature row was normalized by its L1 norm, leaving any zero row unchanged. After removing self-loops, inserting reverse edges and deduplicating arcs, the graph had 2,708 vertices and 10,556 directed arcs.

The two-layer mean GraphSAGE predictor used widths 1,433, 32 and 7. Each layer added an affine transform of the center and the incoming mean of a separate bias-free linear transform of its neighbors. Empty means were zero. A rectified linear unit followed the first layer. Softmax converted the final logits to class probabilities.

Within each class, a NumPy generator seeded with 17019 shuffled the vertices. The first half, rounded down, supplied training labels. The split gave 1,353 training and 1,355 held-out vertices. The model used PyTorch initialization seed 107 and 100 full-graph Adam steps with training-label cross-entropy, learning rate 0.01 and weight decay 0.0005. All comparisons used the same frozen weights.

## Sampling and event

After excluding targets of earlier pilot and audit runs, 63 held-out vertices had degree 8 to 20. A uniform draw without replacement with NumPy seed 2026112404 selected 12 roots. Their observed degrees ranged from 8 to 14. For each root and fanout schedule, the merged batch added 31 companions to the root. The uniform policy sampled 31 distinct vertices from all other vertices. The enriched policy drew one neighbor uniformly, then sampled 30 distinct vertices from the remaining population, excluding both the root and the chosen neighbor. Further neighbors could enter this second draw.

For each of 4,096 replicates per root, policy and schedule, companions were redrawn and mode order was randomized. The singleton and merged modes used the same PyTorch seed within a pair. Each mode used directional first discovery without replacement on the CPU with PyTorch 2.7.1 and pyg-lib 0.5.0. The pairing need not produce identical sampled rows. A failure occurred if any class probability at the root differed from its frozen full-graph value by **more than 0.05** in absolute value. This event measures fidelity to the same predictor, independently of the correct label.

## Reanalysis

In `results/native_flags.npz`, `roots` gives zero-based content-row indices. The binary array `native` has shape (2, 2, 12, 4096, 2). Its axes index schedule ([8, 2], [2, 8]), companion policy (uniform, enriched), root, replicate and mode (singleton, merged), respectively. The 393,216 flags exclude the earlier pilot and simulator draws.

Within each of 32 consecutive blocks, average the paired difference (merged minus singleton) over 128 replicates per root and all 12 roots. Multiply by 100 for percentage points (pp). Each reported interval uses the mean of the 32 block values plus or minus the 97.5th percentile of Student's t distribution with 31 degrees of freedom times the sample standard deviation divided by the square root of 32. These pointwise 95% intervals quantify Monte Carlo uncertainty conditional on the chosen roots and fit. They provide no simultaneous coverage guarantee across the four contrasts.

The original local protocol specified an illustrative tolerance of ±1 pp for the shift in failure probability before the initial panel results were examined. It used simultaneous intervals for its original simulator contrasts. The tolerance was a design choice without external preregistration or empirical calibration. The 4,096-pair native follow-up was planned after the original results were seen and retained the same cutoff, band and targets. Three pointwise intervals fall wholly inside the band. The enriched [8, 2] interval crosses its lower boundary, leaving equivalence unresolved for that contrast.
