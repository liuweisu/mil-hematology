# Sources

## Methods

**Attention pooling.** Ilse M., Tomczak J. M., Welling M. *Attention-based Deep Multiple
Instance Learning.* ICML 2018. [arXiv:1802.04712](https://arxiv.org/abs/1802.04712).
The attention and gated-attention operators in `milhem/models/pooling.py` follow this
paper.

**The MIL formulation.** Dietterich T. G., Lathrop R. H., Lozano-Pérez T. *Solving the
multiple instance problem with axis-parallel rectangles.* Artificial Intelligence 89
(1997) 31–71. The origin of the bag/instance framing and of the MUSK benchmarks.

**Transformer pooling.** The `transformer` operator follows the same idea as the
`att_trans` mode of MONAI's `MILModel`, after Myronenko A. et al., *Accounting for
Dependencies in Deep Learning Based Multiple Instance Learning for Whole Slide
Imaging*, MICCAI 2021, [arXiv:2111.01556](https://arxiv.org/abs/2111.01556).

**MONAI.** `milhem/models/monai_backend.py` wraps
`monai.networks.nets.milmodel.MILModel` (Apache 2.0), the model used in MONAI's PANDA
pathology MIL tutorial:
<https://github.com/Project-MONAI/tutorials/tree/main/pathology/multiple_instance_learning>.
Nothing from MONAI is copied into this repository; it is an optional dependency.

## Data

**BloodMNIST**, used by `milhem/data/bloodmnist.py`, is part of MedMNIST v2 and is
downloaded by the `medmnist` package at run time; it is not redistributed here.

- Yang J., Shi R., Wei D., Liu Z., Zhao L., Ke B., Pfister H., Ni B. *MedMNIST v2 — A
  large-scale lightweight benchmark for 2D and 3D biomedical image classification.*
  Scientific Data 10, 41 (2023). <https://medmnist.com/>
- Acevedo A., Merino A., Alférez S., Molina Á., Boldú L., Rodellar J. *A dataset of
  microscopic peripheral blood cell images for development of automatic recognition
  systems.* Data in Brief 30 (2020) 105474. The source of the BloodMNIST images,
  collected at the Core Laboratory of the Hospital Clinic of Barcelona.

MedMNIST states that the data is **not intended for clinical use**. The same applies to
anything trained on it here.

## Datasets considered and not used

**AML-Cytomorphology_LMU** (Matek C., Schwarz S., Marr C., Spiekermann K., The Cancer
Imaging Archive, 2019, CC BY 3.0): 18,365 expert-labelled single-cell images from 100
AML patients and 100 non-malignant controls. This is the closest public match to the
problem — real patients, real blast cells. It is not the default here because the
download is ~11 GB through an Aspera plugin, which would put the repository's results
out of reach of anyone wanting to reproduce them quickly, and because the public
release distributes images with per-cell morphological classes rather than a per-patient
grouping, so patient-level bags cannot simply be read off it.

**PANDA** (prostate biopsies, the dataset in MONAI's tutorial) needs Kaggle
authentication and a GPU to be worth running, so it is referenced rather than used.
