# Gaussian-coupled Softmax: A Hybrid of Generative and Discriminative Models

Official PyTorch implementation of

> Hideaki Hayashi, "A Hybrid of Generative and Discriminative Models Based on the
> Gaussian-coupled Softmax Layer," *IEEE Transactions on Neural Networks and Learning Systems,* Vol. 36, Issue 2, pp. 2894–2904, DOI: 10.1109/TNNLS.2024.3358113, 2025.

The **Gaussian-coupled softmax layer** is a drop-in replacement for the last
fully connected (softmax) layer of a neural network classifier.  Besides the
usual softmax parameters it holds class-conditional Gaussian distributions over
the feature vector, and a joint prior ties the two parameter sets together
through Bayes' theorem.  A network with this layer is therefore both a
discriminative classifier and a generative (energy-based) model of its input,
which makes it useful for **semi-supervised learning** and **confidence
calibration**.

```
                                     ┌───────────────────────────────────────────┐
 image x ──▶ feature extractor f ──▶ z ─┤ discriminative: p(c|z) = softmax(Wz + b)   │
                                     │ generative:     p(z|c) = N(z | mu_c, Sigma) │
                                     │ joint prior:    W ~ Sigma^-1 mu,  b ~ ...   │
                                     └───────────────────────────────────────────┘
```

## Installation

Python >= 3.8 and PyTorch >= 1.10 are required.

```bash
git clone https://github.com/HideakiHayashi/gc-softmax.git
cd gc-softmax
pip install -r requirements.txt      # torch, torchvision, numpy, matplotlib, pyyaml, medmnist
```

Alternatively use Docker:

```bash
docker build -t gc-softmax .
docker run --rm -it --gpus all --ipc=host -v $(pwd):/workspace -w /workspace gc-softmax bash
```

All datasets (MedMNIST, CIFAR-10, SVHN, MNIST, Fashion-MNIST) are downloaded
automatically into `./data` on first use.

## Quick start

A two-minute example on CPU: semi-supervised classification of synthetic
2-D Gaussian data with only five labeled samples per class (Sec. IV-A).

```bash
python train_synthetic.py --seeds 0            # proposed hybrid model
python train_synthetic.py --seeds 0 --method softmax   # discriminative model only
```

Training on images (GPU recommended):

```bash
# proposed model, BloodMNIST, 10 labeled samples per class
python train.py --config configs/medmnist/bloodmnist.yaml --labels_per_class 10 --seed 1
# discriminative baseline with the same backbone
python train.py --config configs/medmnist/bloodmnist.yaml --labels_per_class 10 --seed 1 --method softmax
```

Each run writes to `results/<dataset>_l<labels>_<method>/seed<seed>/`:

| file | content |
|---|---|
| `log.txt`, `params.json` | training log and all arguments |
| `best_valid_ckpt.pt`, `last_ckpt.pt` | checkpoints (model, replay buffer, arguments) |
| `metrics.json` | test accuracy, ECE and NLL of the best-validation checkpoint |
| `reliability.png` | confidence histogram and reliability diagram |

Use `python scripts/aggregate_results.py results` to print a mean (std) table
over seeds.

## Changing parameters and data

Every option is a command-line flag (`python train.py --help`).  A YAML file
passed with `--config` only changes the defaults, so the typical workflow is
"config for the dataset, flags for what you want to vary":

```bash
python train.py --config configs/medmnist/dermamnist.yaml --labels_per_class 1 --hybrid_weight 1.0 --n_steps 50
```

The most relevant options are

| option | meaning |
|---|---|
| `--dataset` | `bloodmnist dermamnist organamnist organcmnist organsmnist pneumoniamnist cifar10 svhn mnist fashion` (and other 2-D MedMNIST sets) |
| `--method` | `gc_softmax` (proposed) or `softmax` (discriminative baseline) |
| `--labels_per_class` | labeled samples per class; `<= 0` uses all labels |
| `--n_valid` | training samples held out for validation (model selection) |
| `--hybrid_weight` | precision `lambda` of the joint prior coupling both models (Eq. 12) |
| `--p_x_weight`, `--p_y_given_x_weight` | weights of the generative and discriminative terms |
| `--n_steps`, `--sgld_lr`, `--sgld_std`, `--buffer_size` | SGLD sampler for the generative term |
| `--backbone`, `--backbone_args` | feature extractor (see below) |
| `--seed` | random seed; also seeds the train/validation/labeled split (`--split_seed`) |

### Adding a dataset

Add an entry to `DATASET_INFO` in `gcsoftmax/data/__init__.py` (number of
classes, channels and image size) and a constructor in
`gcsoftmax/data/generic.py` or `gcsoftmax/data/medical.py`.

### Adding a backbone

Only Wide-ResNet-28-10 (the network used in the paper) is shipped.  Any module
that maps an image batch to `(B, last_dim)` features can be registered in
`gcsoftmax/models/__init__.py`:

```python
@register_backbone("mynet")
def _build_mynet(in_channels, **kwargs):
    return MyNet(in_channels=in_channels, **kwargs)   # must expose .last_dim
```

and selected with `--backbone mynet --backbone_args '{"width": 64}'`.

### Using the layer in your own model

```python
from gcsoftmax import GaussianCoupledSoftmax

head = GaussianCoupledSoftmax(in_features=640, n_classes=10)
logits = head(z)                        # discriminative output
log_px = head.log_marginal(z)           # generative output, ln p(z) up to a constant
loss = ce_loss + lambda_ * head.coupling_loss()   # Eq. (12)
```

See `train.py` for the full semi-supervised objective (cross-entropy on labeled
data, contrastive-divergence estimate of `ln p(x)` with SGLD on all data, and
the coupling prior).

## Reproducing the experiments

| experiment | script |
|---|---|
| Synthetic data (Sec. IV-A, Fig. 4) | `bash scripts/reproduce_synthetic.sh` |
| MedMNIST, one cell of Table I | `bash scripts/reproduce_medmnist.sh <dataset> <labels_per_class> <gc_softmax\|softmax> [n_seeds]` |
| MedMNIST, whole Table I | `bash scripts/reproduce_medmnist_all.sh [n_seeds]` |
| Generic images, one row of Table II | `bash scripts/reproduce_generic.sh <cifar10\|svhn\|mnist\|fashion> <gc_softmax\|softmax> [n_seeds]` |
| Generic images, whole Table II | `bash scripts/reproduce_generic_all.sh [n_seeds]` |
| Image generation (Appendix C) | `python generate.py <checkpoint> --mode buffer` |

Hyper-parameters are stored in `configs/`.  The values of `lambda`
(`--hybrid_weight`) were selected on the validation set in the paper; the
reproduce scripts use `0.1` for one label per class and `0.01` for ten labels
per class (`0.1` for OrganAMNIST).  On a single A100, one MedMNIST run takes
between 1 and 5 hours for the proposed model and 10 to 40 minutes for the
baseline.

### Differences from the experiments in the paper

The code has been consolidated and cleaned up for release.  Results are
therefore close to, but not bit-identical with, the numbers in the paper.

* **Class prior in the coupling loss.** The bias target in Eq. (12) uses
  `ln pi_c = -ln C`.  The original code used `ln 0.5` for every dataset, which
  only shifts all biases by the same constant and leaves the softmax output
  unchanged.
* **ECE** is computed by `gcsoftmax/metrics.py` (10 equal-width bins over the
  maximum class probability) instead of the `netcal` package.
* The comparative method JEM and the BraTS MRI experiments are not included.

## Repository layout

```
gc-softmax/
├── train.py              # train on image datasets (proposed model or softmax baseline)
├── evaluate.py           # test accuracy / ECE / reliability diagram of a checkpoint
├── generate.py           # draw images from the generative part with SGLD
├── train_synthetic.py    # synthetic 2-D experiment (layer used stand-alone)
├── configs/              # per-dataset default hyper-parameters (YAML)
├── scripts/              # reproduce_*.sh and aggregate_results.py
└── gcsoftmax/            # library
    ├── layers.py         #   GaussianCoupledSoftmax (the proposed layer)
    ├── classifier.py     #   backbone + output layer
    ├── sgld.py           #   SGLD sampler with replay buffer
    ├── metrics.py        #   accuracy, ECE, reliability diagram
    ├── models/           #   backbones (Wide-ResNet); add new ones here
    └── data/             #   datasets, semi-supervised splits, synthetic data
```

## Citation

```bibtex
@article{hayashi2025hybrid,
  author  = {Hideaki Hayashi},
  title   = {A Hybrid of Generative and Discriminative Models Based on the Gaussian-coupled Softmax Layer},
  journal = {IEEE Transactions on Neural Networks and Learning Systems},
  year={2025},
  volume={36},
  number={2},
  pages={2894-2904},
  doi={10.1109/TNNLS.2024.3358113}
}
```

## License and acknowledgements

Released under the Apache License 2.0.  The Wide-ResNet implementation and
the SGLD training loop are adapted from
[JEM](https://github.com/wgrathwohl/JEM) (Grathwohl et al., ICLR 2020,
Apache 2.0).  MedMNIST is by Yang et al. (2021).
