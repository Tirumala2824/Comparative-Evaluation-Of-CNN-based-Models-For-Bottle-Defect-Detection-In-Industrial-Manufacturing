# Comparative Evaluation of CNN-Based Models for Bottle Defect Detection in Industrial Manufacturing

A reproducible study of convolutional networks against an ANN baseline and classical
classifiers for detecting faults in bottle images: cap defects, dents, deformities and
label misalignment. Four implementation paths are included, from a TensorFlow/Keras
model through to convolution and pooling layers written by hand in NumPy.

The repository is a research artifact, not a production inspection system. See
[Limitations](#limitations) before quoting any number from it.

## What is compared

| Model | Framework | Where |
| --- | --- | --- |
| CNN (baseline) | TensorFlow / Keras | [`7thSemProject.py`](7thSemProject.py) |
| CNN with metric logging | TensorFlow / Keras | [`Comparing Algorithm/Cnn_Algorithm.py`](Comparing%20Algorithm/Cnn_Algorithm.py) |
| CNN | PyTorch | [`Cnn_Torch.py`](Cnn_Torch.py) |
| Conv2D / MaxPool2D from scratch | NumPy only | [`BuildCnn.py`](BuildCnn.py) |
| ANN (dense baseline) | TensorFlow / Keras | [`Comparing Algorithm/Cnn_Algorithm.py`](Comparing%20Algorithm/Cnn_Algorithm.py) |
| Random Forest, Decision Tree, Logistic Regression, SVM | scikit-learn | [`Comparing Algorithm/Algorithm_accuracy.py`](Comparing%20Algorithm/Algorithm_accuracy.py) |

The classical baselines train on flattened 128x128 pixel vectors, which is what makes
the CNN-versus-flat-features comparison meaningful. `BuildCnn.py` re-implements
convolution, max pooling and the forward pass in plain NumPy so the framework results
can be checked against a transparent implementation.

## Committed results

`Comparing Algorithm/CNN_metrics.csv` and `ANN_metrics.csv` hold per-epoch training
and validation curves from a 100-epoch run of each deep model:

| Model | Validation accuracy, epoch 1 | Best validation accuracy | Final validation accuracy | Final training accuracy |
| --- | --- | --- | --- | --- |
| CNN | 11.1% | 77.8% (epoch 28) | 77.8% | 100% |
| ANN | 22.2% | 77.8% (epoch 18) | 72.2% | 100% |

Reading these honestly:

- Both deep models converge to the same peak validation accuracy of 77.8%. On this
  split, the CNN does not beat the ANN by a measurable margin.
- Training accuracy reaches 100% while validation accuracy plateaus near 78%, which is
  overfitting on a small dataset, not a sign of a strong model.
- The accuracies step in units of 1/9 (validation) and 1/73 (training), so the split
  held roughly 73 training and 9 validation images. One validation image is worth
  11 accuracy points, which is why the validation curve jumps.
- No accuracy values are committed for the Random Forest, Decision Tree, Logistic
  Regression or SVM sweeps. `Algorithm_accuracy.py` prints them to stdout only.

## Repository layout

```
7thSemProject.py                     Keras CNN: load, preprocess, train, evaluate
BuildCnn.py                          NumPy Conv2D / MaxPool2D / forward pass from scratch
Cnn_Torch.py                         PyTorch CNN with a custom Dataset and DataLoader
Comparing Algorithm/
  Cnn_Algorithm.py                   Keras CNN + ANN, writes {algorithm}_metrics.csv
  Algorithm_accuracy.py              scikit-learn baselines over flattened pixels
  Data_Visulization.py               Class-conditional image sampling and previews
  Output_Visualization.py            Accuracy and loss comparison plots
  Deplolyment_Using_Streamlit.py     Click-through Streamlit walkthrough
  CNN_metrics.csv, ANN_metrics.csv   Committed per-epoch training history
docs/architecture.md                 Scope, research boundary and design notes
tests/                               Artifact and repository-hygiene smoke tests
```

## Getting started

```bash
git clone https://github.com/Tirumala2824/Comparative-Evaluation-Of-CNN.git
cd Comparative-Evaluation-Of-CNN
pip install -r requirements.txt
```

The image dataset is not committed. Point the scripts at your own copy, organised as
one subfolder per class:

```
images/
  good/
  dented_cap/
  misaligned_label/
  ...
```

Every script reads the dataset location from the `BOTTLE_DATASET_DIR` environment
variable and falls back to `images/` in the current directory:

```bash
export BOTTLE_DATASET_DIR=/path/to/images
python 7thSemProject.py
python "Comparing Algorithm/Cnn_Algorithm.py"    # writes *_metrics.csv to the cwd
python "Comparing Algorithm/Algorithm_accuracy.py"
```

Streamlit walkthrough, using the committed metrics CSVs:

```bash
streamlit run "Comparing Algorithm/Deplolyment_Using_Streamlit.py"
```

Tests:

```bash
pytest tests/
```

## Limitations

- **Small dataset, single split.** No cross-validation and no held-out test set, so
  the reported accuracy is a validation estimate on nine images.
- **`Algorithm_accuracy.py` runs on import.** The scikit-learn sweep executes at module
  level, so importing it also trains the baselines. The Streamlit dashboard imports it
  defensively and still loads when the dataset is absent.
- **No experiment tracking.** Hyperparameters live in the scripts and results are
  printed to stdout rather than recorded per run.
- **Research scope only.** A production system would need versioned datasets, label
  quality controls, deterministic configuration, model and metric tracking, latency
  and hardware testing, monitoring, and a documented human-review path.
- `Comparing Algorithm/__pycache__` is tracked and should be removed in a cleanup
  change.

## Project governance

- Contributions: [`CONTRIBUTING.md`](CONTRIBUTING.md)
- Security reports: [`SECURITY.md`](SECURITY.md)
- License: [`LICENSE`](LICENSE) (MIT)
- Change history: [`CHANGELOG.md`](CHANGELOG.md)
- Architecture and scope: [`docs/architecture.md`](docs/architecture.md)
