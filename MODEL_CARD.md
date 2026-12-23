# Model card — milhem attention MIL

## What the model does

Takes a set of per-cell measurements from one blood sample and returns a single
probability that the sample is abnormal, plus a weight per cell showing which cells the
decision rested on. Cells are encoded individually by a shared two-layer MLP; the bag
is pooled by one of mean, max, attention, gated attention or a transformer encoder; a
linear head produces one logit.

## Intended use

Methodological research and teaching: comparing MIL pooling operators, measuring how
detection degrades as a rare cell population becomes rarer, and checking whether
attention finds the cells that carry the signal. It is a demonstration of method.

## Out of scope

Not a diagnostic device, not validated on clinical data, and not to be used to inform
care. The headline results come from a simulation written for this repository. The
BloodMNIST track uses real cell images, but its bags are drawn at random rather than
taken from real patients, and MedMNIST states the data is not for clinical use.

## Training data

- **Simulated analyser output.** Six channels per cell, four overlapping normal
  populations with per-sample proportions and per-sample drift, and in positive samples
  a blast-like population at a configurable prevalence (2% by default). Default run:
  600 samples, about 200 cells each, split 60/20/20.
- **BloodMNIST virtual samples (optional).** Real single-cell images, grouped into
  bags by random draw. Cells are drawn within a split, so no cell appears in two
  splits; the PCA that reduces images to features is fitted on training cells only.

## Evaluation

Held-out test split, read once, with weights restored from the best validation epoch.
AUROC, average precision, balanced accuracy and Brier score; 95% percentile bootstrap
intervals over samples; three seeds reported as mean ± SD. Instance localisation AUROC
scores attention weights against per-cell truth over positive bags only, and that truth
is never used in training.

## Results at a glance

On the default simulation (2% abnormal cells), gated attention reaches AUROC
0.992 ± 0.004 against 0.765 ± 0.148 for averaging over cells, with instance
localisation AUROC 0.985 ± 0.013. At 0.5% prevalence the gap widens to 0.968 against
0.569. Full tables are in the README; raw numbers are in `results/`.

## Known limitations and failure modes

- Performance on the simulation says nothing about real analyser data, which carries
  label noise, pre-analytical variation and between-site shift that the simulation does
  not model.
- Attention weights indicate what the model used, which is not the same as a clinical
  explanation; a cell receiving high attention is not thereby abnormal.
- Calibration is reported (Brier) but not corrected; the positive-class weighting in the
  loss pushes probabilities away from the base rate, and mean pooling in particular is
  poorly calibrated here.
- With very large bags, attention over thousands of cells concentrates on a few, and
  the effective sample size per bag falls; this has not been characterised beyond ~400
  cells.
- Binary labels only.

## Ethical and privacy considerations

No personal data is used or distributed. BloodMNIST is downloaded by the user from its
own source under its own licence. Were this approach applied to routine care data, the
relevant questions would be legal basis and governance for secondary use, group-aware
splits by patient rather than by sample, and whether performance holds across
subgroups — none of which this repository addresses.

## Licence and citation

MIT. Methods and data sources are cited in `CITATIONS.md`; the attention operator is
from Ilse, Tomczak and Welling (2018).
