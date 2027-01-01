# Experiment 27 pre-registered protocol

Written before any exp27 run.

## Goal and baseline

- Target: CogTotalComp_AgeAdj (NIH Toolbox total cognition, age-adjusted), exact
  exp20/exp17 HCP Young Adult cohort, n = 960.
- Splits: the same 20 fresh family-batch-grouped split designs used by exp20-24
  (seeds 20270103 + 1000*r, r = 0..19; 10 outer folds each; inner 4-fold
  subject-unique tuning inside each outer-training fold).
- Baseline: the exp20 exact-S3 seven-input NNLS stack (five Schaefer task
  scales 100/200/400/600/1000, exact-S3 Schaefer-200 rest, 86-contrast
  Schaefer-1000 ridge), median r = 0.6802 on these 20 seeds.
- All transforms, target standardisations, labels, feature standardisations,
  alphas, NNLS weights and mappings are fitted on outer-training rows only.
  Outer-test targets never enter any fit or hyperparameter choice.

## Lever 1 - target transforms

Two variants, both using the same seven feature blocks as the baseline and the
same outer/inner folds:

1. **Rank-normalised target ridge.** Residualise IQ on the baseline covariate
   design (age, sex, seven task motions) within the outer-training fold. Within
   each training set (outer-training for the outer fit, inner-training for each
   inner fit), rank-normalise the residual target with Blom scores
   `Phi^-1((rank - 0.375)/(n + 0.25))`. Fit kernel ridge with the baseline alpha
   grid [0.01, 0.1, 1, 10, 100, 1000, 10000, 100000], tuning alpha on inner
   4-fold mean squared error of the normal-score target (inner-test normal
   scores are mapped through the inner-training empirical CDF). Map predictions
   back to the IQ-residual scale with the inverse empirical quantile map of
   the training residuals; add the covariate prediction.
2. **High/low logistic target.** Within each training set, split the
   covariate-residual IQ at its training median into balanced high (+1) and
   low (-1) labels. Fit L2-regularised kernel logistic regression with the
   exact logistic log loss
   `sum log(1 + exp(-t f)) + alpha * ||w||^2` on the same feature blocks. Alpha
   comes from the same fixed grid and is tuned on inner 4-fold mean logistic
   loss on inner-test labels (defined by the inner-training median). Map
   predicted high probabilities back to IQ-residual units with the training
   residual empirical quantile map; add the covariate prediction.

Each transform produces seven base scores and one NNLS stack fitted on
inner-OOF base scores inside each outer-training fold, exactly like the
baseline stack. The primary comparison is the stack versus the exp20 0.6802
stack on the same 20 fresh seeds.

## Lever 2 - multi-task learning

- Auxiliary targets (all complete for all 960 cohort subjects; cognitive
  NIH Toolbox age-adjusted subtests; no demographic target): PicSeq_AgeAdj,
  CardSort_AgeAdj, Flanker_AgeAdj, ListSort_AgeAdj, PicVocab_AgeAdj,
  ReadEng_AgeAdj, ProcSpeed_AgeAdj.
- Same seven feature blocks and folds as the baseline. Within each training
  set, residualise IQ and each auxiliary target on the baseline covariate
  design, standardise each residual target to mean 0, SD 1, and fit a
  hierarchical multi-task kernel ridge:
  - shared target = equal-weight mean of the eight standardised targets;
  - IQ-specific deviation = standardised IQ minus the shared target;
  - shared component penalty = alpha; IQ-specific deviation penalty = 4*alpha
    (pre-specified coupling ratio 4, not tuned).
  This is a joint linear multi-task model: the shared weight vector is
  estimated from IQ plus all seven auxiliary targets, and the IQ readout adds
  the IQ-specific deviation. Alpha comes from the same fixed grid and is tuned
  on inner 4-fold IQ residual mean squared error (the readout target) only.
  Predictions are mapped back to IQ-residual units with the training IQ
  residual mean and SD, then the covariate prediction is added. The seven
  multi-task IQ base scores enter the same NNLS stack recipe.

## Kill rule and labels (written before running)

- **Kill rule:** For each lever, if no variant gives a fresh-seed paired 95%
  delta-r interval against the exp20 0.6802 baseline with its lower bound
  above zero, stop that lever, report it as a dead end, and say so in one line.
  Do not tune hyperparameters after seeing results.
- **Record rule:** A result counts as a record only if its median r point
  estimate is above 0.68 and its fresh-seed paired interval against the
  baseline is above zero. Anything at or below 0.68 is labelled a tie or
  replication, not a record.
- Only aggregate results are committed. No subject rows, subject IDs, raw
  images or credentials enter the repository or site.
