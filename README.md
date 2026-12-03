# SACRO-ML: Disclosure Control Tools for ML Models

[![arXiv](https://img.shields.io/badge/arXiv-2212.01233-b31b1b.svg)](https://arxiv.org/abs/2212.01233)
[![PyPI package](https://img.shields.io/pypi/v/sacroml.svg)](https://pypi.org/project/sacroml)
[![Conda](https://img.shields.io/conda/vn/conda-forge/sacroml.svg)](https://github.com/conda-forge/sacroml-feedstock)
[![Python versions](https://img.shields.io/pypi/pyversions/sacroml.svg)](https://pypi.org/project/sacroml)
[![codecov](https://codecov.io/gh/AI-SDC/SACRO-ML/branch/main/graph/badge.svg?token=AXX2XCXUNU)](https://codecov.io/gh/AI-SDC/SACRO-ML)
[![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/AI-SDC/SACRO-ML)

An increasing body of work has shown that [machine learning](https://en.wikipedia.org/wiki/Machine_learning) (ML) models may expose confidential properties of the data on which they are trained. This has resulted in a wide range of proposed attack methods with varying assumptions that exploit the model structure and/or behaviour to infer sensitive information.

The `sacroml` package is a collection of tools and resources for managing the [statistical disclosure control](https://en.wikipedia.org/wiki/Statistical_disclosure_control) (SDC) of trained ML models. In particular, it provides:

* A **safemodel** package that extends commonly used ML models to provide *ante-hoc* SDC by assessing the theoretical risk posed by the training regime (such as hyperparameter, dataset, and architecture combinations) *before* (potentially) costly model fitting is performed. In addition, it ensures that best practice is followed with respect to privacy, e.g., using [differential privacy](https://en.wikipedia.org/wiki/Differential_privacy) optimisers where available. For large models and datasets, *ante-hoc* analysis has the potential for significant time and cost savings by helping to avoid wasting resources training models that are likely to be found to be disclosive after running intensive *post-hoc* analysis.
* An **attacks** package that provides *post-hoc* SDC by assessing the empirical disclosure risk of a model through a variety of simulated attacks *after* training. It provides an integrated suite of attacks with a common application programming interface (API) and is designed to support the inclusion of additional state-of-the-art attacks as they become available. In addition to membership inference attacks (MIA) such as the likelihood ratio attack ([LiRA](https://doi.org/10.1109/SP46214.2022.9833649)), quantile regression MIA ([QMIA](https://proceedings.neurips.cc/paper_files/paper/2023/file/01328d0767830e73a612f9073e9ff15f-Paper-Conference.pdf)), and attribute inference, the package provides novel [structural attacks](https://www.tdp.cat/issues26/tdp.a552a25.pdf) that report cheap-to-compute metrics, which can serve as indicators of model disclosiveness after model fitting, but before needing to run more computationally expensive MIAs.
* Summaries of the results are written in a simple human-readable report.

See below for a summary of currently supported attacks.

## Installation

### Python Package Index

```
$ pip install sacroml
```

Note: macOS users may need to install libomp due to a dependency on XGBoost:
```
$ brew install libomp
```

### Conda

```
$ conda install sacroml
```

## Usage

Quick-start example:

```python
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from sacroml.attacks.likelihood_attack import LIRAAttack
from sacroml.attacks.target import Target

# Load dataset
X, y = load_breast_cancer(return_X_y=True, as_frame=False)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3)

# Fit model
model = RandomForestClassifier(min_samples_split=2, min_samples_leaf=1)
model.fit(X_train, y_train)

# Wrap model and data
target = Target(
    model=model,
    dataset_name="breast cancer",
    X_train=X_train,
    y_train=y_train,
    X_test=X_test,
    y_test=y_test,
)

# Create an attack object and run the attack
attack = LIRAAttack(n_shadow_models=100, output_dir="output_example")
attack.attack(target)
```

## Supported Attacks

| Attack | Description |
|---|---|
| [`ThresholdAttack`](https://sacro-ml.sacro-tools.org/attacks/threshold.html) | Simple threshold-based MIA |
| [`LIRAAttack`](https://sacro-ml.sacro-tools.org/attacks/likelihood.html) | Likelihood ratio MIA |
| [`QMIAAttack`](https://sacro-ml.sacro-tools.org/attacks/qmia.html) | Quantile regression MIA |
| [`ClassifierAttack`](https://sacro-ml.sacro-tools.org/attacks/classifier.html) | MIA via a trained attack classifier |
| [`AttributeAttack`](https://sacro-ml.sacro-tools.org/attacks/attribute.html) | Attribute inference (reports Attribute Risk Ratio) |
| [`StructuralAttack`](https://sacro-ml.sacro-tools.org/attacks/structural.html) | Structural metrics: generalisation gap, $k$-anonymity, class disclosure, etc. |
| [`InstanceBasedAttack`](https://sacro-ml.sacro-tools.org/attacks/instance.html) | Detects stored training data in instance-based models (e.g., SVM, kNN) |
| [`MetaAttack`](https://sacro-ml.sacro-tools.org/attacks/meta.html) | Aggregates per-record vulnerability from multiple attacks. |

Classification and regression models from [scikit-learn](https://scikit-learn.org) and [PyTorch](https://pytorch.org) are broadly supported within the package. `ThresholdAttack`, `LIRAAttack`, and `StructuralAttack` also support scikit-learn preprocessors (e.g., PCA), and `ClassifierAttack` can run without a model if you supply `proba_train` and `proba_test` signals via the [`Target`](https://sacro-ml.sacro-tools.org/attacks/target.html), enabling them to be run if a model was produced in another language. Any scikit-learn `BaseEstimator` compatible model should work, including [OpenDP](https://docs.opendp.org/)'s PCA and [diffprivlib](https://github.com/IBM/differential-privacy-library) models.

For more information, see the [examples](examples/).

## Documentation

See [API documentation](https://ai-sdc.github.io/SACRO-ML/).

## Contributing

See our [contributing](CONTRIBUTING.md) guide.

## Acknowledgement

This work was supported by UK Research and Innovation as part of the Data and Analytics Research Environments UK ([DARE UK](https://dareuk.org.uk)) programme, delivered in partnership with Health Data Research UK (HDR UK) and Administrative Data Research UK (ADR UK). The specific projects were Semi-Automated Checking of Research Outputs ([SACRO](https://gtr.ukri.org/projects?ref=MC_PC_23006); MC_PC_23006), Guidelines and Resources for AI Model Access from TrusTEd Research environments ([GRAIMATTER](https://gtr.ukri.org/projects?ref=MC_PC_21033); MC_PC_21033), and [TREvolution](https://dareuk.org.uk/trevolution) (MC_PC_24038). This project has also been supported by MRC and EPSRC ([PICTURES](https://gtr.ukri.org/projects?ref=MR%2FS010351%2F1); MR/S010351/1).

<img src="docs/source/images/UK_Research_and_Innovation_logo.svg" width="20%" height="20%" padding=20/> <img src="docs/source/images/health-data-research-uk-hdr-uk-logo-vector.png" width="10%" height="10%" padding=20/> <img src="docs/source/images/logo_print.png" width="15%" height="15%" padding=20/>
