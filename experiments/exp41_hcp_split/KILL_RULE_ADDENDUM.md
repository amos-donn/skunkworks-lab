# Experiment 41 kill rule — pre-extraction amendment 1 (fixed-effects algebra correction)

Date written: 2027-01-02, before any cohort extraction (only S3 metadata on 100307 WM had been read; no parcel maps for the cohort, no split-half values, no classifier or motion fits had been computed).

This amendment corrects the data-recovery and QC algebra in `KILL_RULE.md` (commit `ffb0cf97251c5d7be74acd3478a9e5d88bcb82df`). **All numeric thresholds, controls, gates, seed rules and labels in `KILL_RULE.md` are unchanged.** The original pre-registration remains in place; this file only corrects what `pe1` and `res4d` mean in FSL fixed effects.

## What was wrong in the original text

The original text assumed the two level-2 run inputs enter an unweighted OLS design X = [1, 1], so that `pe1` would be the simple mean of the two run maps and the two `res4d` volumes would sum to zero. That assumption is false for HCP's combined level-2 MSMAll FEAT fits.

Verified from S3 metadata and a one-subject header/QC read (100307, WM cope11; no cohort values):

- `design.fsf` sets `fmri(mixed_yn) = 3`. In FSL FEAT, `3` means **fixed effects (FE), implemented as a standard weighted fixed-effects model** (FLAME with random-effects variance forced to zero; weights are the reciprocal lower-level variances). It is not unweighted OLS.
- `design.mat` is one column of ones over two points (`X = [1, 1]`), `design.con` is `[1]`, and `design.fsf` lists `feat_files(1) = tfMRI_{TASK}_RL...` and `feat_files(2) = tfMRI_{TASK}_LR...`.
- Therefore `pe1` is the precision-weighted mean across the two run inputs, not the unweighted mean. `res4d.dtseries.nii` has two volumes (one per lower-level input, `npts = 2`), each being that input's residual `run_i - pe1` in the original cope units. Because the fit is weighted, `res0 + res1` is not zero in general. On 100307 WM cope11, `res0 * res1 < 0` at 100% of the 59,412 cortical vertices, and `pe1` matches the archived exp32 combined parcel map to ~1e-6, while `pe1 + 0.5*(res0 + res1)` does not.
- CIFTI-2 stores the time dimension fastest. Nibabel on the 2-volume `res4d` reports shape `(2, 91282)`; the raw cortical bytes are interleaved per grayordinate. The cortical block for both volumes is one contiguous range of `2 * 59,412 * 4 = 475,296` bytes at `vox_offset`, reshaped to `(59,412, 2)`: column 0 is the first input (RL under the standard `feat_files` order) and column 1 is the second input (LR). The original text's byte count was right, but the reshape must be interleaved (time fastest), not two separate 59,412-float slabs spaced 91,282 floats apart.

## Corrected recovery (fixed algebra; no data-driven sign or scale choice)

- Read the 540-byte header of `pe1.dtseries.nii` and `res4d.dtseries.nii`, and parse `design.fsf` for each subject-task to read the `feat_files(1)` and `feat_files(2)` order. Map the two residual columns by that parsed input order: `run_i = pe1 + res4d[:, input_i]`.
- Store the two run maps in canonical order `[RL, LR]` (labels as listed in `design.fsf`), whatever the file order. If `design.fsf` does not list exactly two inputs, one RL and one LR, stop as **dead end**.
- `pe1` is the combined fixed-effect map that exp11/exp32 downloaded as `cope1.dtseries.nii` (verified identical to 100307 WM `cope1` cortical values, max abs difference 0.0).
- The exp37-style **full task feature** for controls and the seven-input stack remains `0.5 * (run_LR + run_RL)` (the unweighted mean of the two independent run maps, exactly as exp37 defined `full = 0.5*(half_a + half_b)`). Because `pe1` is a weighted FE mean, this full feature is **not** required to equal `pe1` or the cached exp32 combined parcel maps. Report its correlation and parcel-level difference from `pe1`/cached features as a descriptive check only.

## Corrected required data-integrity QC (replaces the QC bullet in `KILL_RULE.md`)

All 960 subjects × 7 tasks must be present and finite, with:

1. `design.fsf` parsed for every subject-task: exactly two `feat_files`, one RL and one LR; if any subject-task fails, stop as **dead end**.
2. For every subject-task: both residual columns finite; residuals have opposite signs (`res0 * res1 <= 0`) at **>= 99% of the 59,412 cortical vertices**. On 100307 WM cope11 this is 100%; if the cohort minimum is below 99%, stop as **dead end**.
3. At both Schaefer-200 and Schaefer-1000, `P @ pe1` matches the cached exp32 combined features (`X200`/`X1000` in `~/hcp_cache/exp32/hcp_features.npz`) for all 960 × 7 rows with **max abs difference <= 1e-4**. If not, stop as **dead end**.
4. No requirement that `pe1`, `0.5*(run_LR + run_RL)`, or the residual sum match each other beyond the identity `run_i = pe1 + res_i`. No sign, scale, threshold or subset is chosen from the gate data.

Streaming budget remains: 540-byte headers + 237,648 bytes `pe1` + 475,296 bytes `res4d` per subject-task = about 4.80 GB decimal, plus each subject-task `design.fsf` (about 10 KB; ~0.07 GB total) and tiny motion text reads, about 4.87 GB total, below the 6 GB cap. Raw bytes are held in memory only for the current subject and discarded after parcel means are saved.

## Unchanged items

- Split-half Pearson r between the two independent run maps per subject/task; Fisher-z means; pooled r = tanh(mean of task mean z); bootstrap 1,000 subject resamples within task, seed 20270126; pooled, per-task and min-task intervals.
- Pass bars: pooled r >= 0.50; pooled CI lower > 0.30; every task mean r >= 0.50; task decoding accuracy >= 0.50 and balanced >= 0.40; motion mean |r| < 0.50 and motion-adjusted accuracy >= 0.50 and balanced >= 0.40; all at both Schaefer-200 and Schaefer-1000.
- Gate rule and labels: gate fail = **dead end**, line stays retired; gate pass = 0.6802 line reinstated as a **replication** of the Sripada 0.68 precedent (in-cohort HCP Young Adult only), never a record; conditional seven-input stack on fresh family-batch-grouped seeds 20270203 + 1000*r (r = 0..19), no tuning; stack median r >= 0.68 = replication, below 0.68 = tie; record never assigned.
- Conditional stack task-scale features are the run-level mean `0.5*(run_LR + run_RL)` at Schaefer-100/200/400/600/1000, parcelized from the same reconstructed maps; rest block and 86-contrast score are mandatory inputs, and if either is unavailable within the 6 GB cap the stack rerun is reported as not run, with no substitution.
