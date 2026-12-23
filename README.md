# milhem — multiple-instance learning on cell-level blood data

A blood analyser measures every cell in a sample; the report keeps a handful of summary
numbers, and the diagnosis belongs to the patient, not to any single cell. That is
exactly the setting multiple-instance learning (MIL) was invented for: a **bag** of
instances with one label on the bag. This repository trains, validates and tests MIL
models on that structure, with an emphasis on the question a lab would actually ask —
**how rare can the abnormal cells be before the model stops seeing them, and does the
model look at the right cells?**

Everything runs on a laptop CPU. The headline experiment takes about two minutes.

```bash
pip install -e .
milhem --config configs/synthetic_default.yaml compare    # the table below
milhem --config configs/synthetic_default.yaml sweep      # the figure below
```

---

## What is here

| | |
|---|---|
| **Pooling operators** | mean and max baselines, attention and gated attention (Ilse et al., 2018), and a transformer encoder over instances — all permutation-invariant and mask-aware, both properties under test |
| **Datasets** | a simulated analyser (no download), virtual samples built from real BloodMNIST cells (one `pip install`), and a loader for the classic MUSK/Fox/Tiger/Elephant benchmarks |
| **Evaluation** | AUROC, average precision, balanced accuracy and Brier score; bootstrap confidence intervals; repeated seeds reported as mean ± SD; group-aware, stratified splits |
| **Interpretability** | attention weights scored against held-out per-cell truth, so "the model explains itself" is a measured number rather than a claim |
| **Optional MONAI backend** | a thin adapter around `monai.networks.nets.milmodel.MILModel` for bags of cell *images* |

## Results

### Averaging over cells loses a rare population; MIL does not

600 simulated samples, about 200 cells each, where a positive sample is **2% abnormal
cells**. Three seeds, mean ± SD, held-out test split.

| Pooling | Sample AUROC | Average precision | Brier | Instance AUROC | s / run |
|---|---|---|---|---|---|
| mean (not MIL) | 0.765 ± 0.148 | 0.760 | 0.225 | 0.996 | 12 |
| max | **0.995 ± 0.004** | 0.996 | 0.035 | 0.971 | 6 |
| attention | 0.992 ± 0.007 | 0.994 | 0.037 | 0.970 | 6 |
| gated attention | 0.992 ± 0.004 | 0.994 | 0.059 | 0.985 | 7 |
| transformer | **0.995 ± 0.004** | 0.996 | 0.025 | **0.994** | 71 |

95% bootstrap CI on the first seed: mean 0.501–0.699, gated attention 0.962–1.000.

![Pooling comparison](docs/figures/pooling_comparison.png)

Two honest readings of this table. First, the baseline that averages over all cells —
which is what a summary statistic does — is both worse and far less stable across
seeds. Second, **attention does not beat max pooling here**. At this difficulty the
task is not hard enough to separate them, and the reason to prefer attention is not
accuracy but that it says which cells it used. Reporting that is more useful than
picking the setting where attention happens to win.

### How rare can the abnormal cells get?

| Abnormal cells in a positive sample | mean | max | gated attention |
|---|---|---|---|
| 0.5% | 0.569 | 0.961 | **0.968** |
| 1% | 0.552 | 0.987 | **0.987** |
| 2% | 0.702 | 0.993 | 0.991 |
| 5% | 0.939 | 1.000 | 1.000 |
| 10% | 0.997 | 1.000 | 1.000 |

![Prevalence sweep](docs/figures/prevalence.png)

Below about 2%, averaging falls to near chance while the MIL operators are still near
ceiling. This is the entire argument for MIL on cell-level data, measured rather than
asserted.

### The attention lands on the right cells

Per-cell labels exist in the simulation but are never shown to the model; they are kept
to score the attention weights afterwards. Pooling every cell of every positive test
sample, gated attention separates abnormal from normal cells with an AUROC of
**0.985 ± 0.013**. In the sample below, **all 10 abnormal cells out of 222 are in the
model's top 10 attention weights**.

![One sample's attention](docs/figures/attention_example.png)

Reproduce with `python scripts/attention_example.py`.

---

## The datasets, and why these

**1. A simulated analyser (default, no download).** Each cell is a six-channel vector
drawn from four overlapping normal populations whose proportions vary per sample, with
per-sample drift standing in for instrument or day-to-day variation; positive samples
add a small blast-like population whose centre sits partly inside the normal cloud.

Simulation is the default for one reason: *the ground truth per cell is known*. On real
weakly labelled data there is no way to check whether attention found the cells that
matter, and no way to dial prevalence down until the method fails. Both questions are
the point of this repository, and both are unanswerable on real data. The simulation is
not a model of any disease, and nothing here should be read as a clinical result.

**2. Virtual samples from real cells — BloodMNIST.** 17,092 expert-annotated images of
single peripheral-blood cells in 8 classes (MedMNIST v2, from Acevedo et al. at the
Hospital Clinic of Barcelona). Chosen because the morphology is real, it downloads
itself with one `pip install`, and at 28×28 it trains on a CPU, so the results can be
reproduced without a GPU.

```bash
pip install -e ".[bloodmnist]"
milhem bloodmnist --target-class 3 --prevalence 0.03   # immature granulocytes
```

Honest caveat, stated here and in the code: BloodMNIST has **no patient identifiers**,
so there are no real samples. A bag is a *virtual sample* — a draw of real cells,
positive when it contains at least one cell of the target class. That is a faithful MIL
problem on real morphology and not a claim about any disease. MedMNIST states the data
is not intended for clinical use.

**3. MUSK1, MUSK2, Fox, Tiger, Elephant.** The benchmarks every MIL paper reports since
Dietterich et al. (1997), so an implementation can be checked against published numbers
instead of only against itself. Not redistributed; `milhem.data.benchmarks` reads a
local copy and tells you where to put one.

The dataset that would fit best is **AML-Cytomorphology_LMU** — 18,365 single cells from
100 AML patients and 100 controls, on TCIA under CC BY 3.0. It is discussed in
[CITATIONS.md](CITATIONS.md) and not used here: the download is ~11 GB through an Aspera
plugin, and the public release gives per-cell morphological classes rather than a
per-patient grouping, so patient-level bags cannot be read straight off it.

---

## Method

```
cells (n × 6)  ──▶  shared encoder  ──▶  pooling over the bag  ──▶  sample logit
                     (MLP, per cell)      mean | max | attention | transformer
```

- **The encoder is shared across cells**, so a sample with 80 cells and one with 400 go
  through the same model.
- **Bags are padded and masked.** Every pooling operator consumes the mask, and a test
  asserts that padding cannot change a prediction.
- **Permutation invariance is tested**, not assumed: shuffling the cells of a bag must
  leave the logit unchanged, for all five operators.
- **Class imbalance** is handled with a positive weight in `BCEWithLogitsLoss` rather
  than by resampling bags, so every sample is seen once per epoch.
- **Model selection** is on validation AUROC with early stopping; the test split is read
  once, at the end, with the restored best weights.
- **Splits are grouped and stratified.** Bags sharing a `sample_id` prefix (one patient,
  one slide) always land in the same split — the most common way a weakly supervised
  result gets quietly inflated.

### Images instead of feature vectors

For bags of cell images, `milhem.models.monai_backend.MonaiMIL` wraps MONAI's
`MILModel`, which takes `[B, N, C, H, W]` and offers `mean`, `max`, `att`, `att_trans`
and `att_trans_pyramid`. MONAI is an optional extra; nothing else imports it.

```bash
pip install -e ".[monai]"
```

---

## Reproducing

```bash
git clone https://github.com/liuweisu/mil-hematology.git
cd mil-hematology
pip install -e ".[dev]"

pytest -q                                              # 18 tests, ~11 s
milhem --fast --no-figures train                       # smoke run, seconds
milhem --config configs/synthetic_default.yaml compare # ~2 min on 2 CPU cores
milhem --config configs/synthetic_default.yaml sweep   # ~4 min
python scripts/attention_example.py
```

Every run writes its full configuration, seed and metrics to `results/*.json`, and every
figure in this README is drawn from those files by `milhem/plots.py`. Nothing in the
tables was typed by hand. Seeds fix Python, NumPy and torch, and CI runs the suite on
Python 3.10 and 3.12 plus an end-to-end smoke run.

```
src/milhem/
  data/        bags.py (container, padding, grouped splits), synthetic.py,
               bloodmnist.py, benchmarks.py
  models/      pooling.py (the five operators), mil.py, monai_backend.py
  train.py     training loop, early stopping, evaluation
  metrics.py   AUROC/AP/Brier, bootstrap CIs, instance localisation
  experiments.py, plots.py, cli.py
```

## Limitations

- The headline numbers are **simulated**. They measure the method, not any disease, and
  the simulation is far kinder than real data: no label noise, no pre-analytical
  variation, no distribution shift between hospitals.
- Binary classification only. Multi-class and ordinal labels (grading) are not
  implemented.
- The transformer operator is ~10× slower than the rest for no measurable gain at this
  difficulty; it is included because dependence between cells should matter on harder
  data, not because it helped here.
- Instance-level scores for mean and max pooling come from the classification head
  rather than from attention, so that column compares two different kinds of quantity.
- No external validation, no calibration against a reference method, and nothing here
  has been tested on clinical data.

See [MODEL_CARD.md](MODEL_CARD.md) for intended use and [CITATIONS.md](CITATIONS.md) for
sources.

## Licence

MIT — see [LICENSE](LICENSE). Not for clinical use.
