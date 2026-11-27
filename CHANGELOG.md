# Changelog

All notable changes to this project are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and releases follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- `requirements.txt` covering the TensorFlow, PyTorch, scikit-learn, Streamlit and test dependencies.
- README rewritten as a full project document: what is compared, the committed CNN and ANN results, repository layout, dataset setup and a limitations section.

### Changed

- Dataset location is now read from the `BOTTLE_DATASET_DIR` environment variable, falling back to `images/`, in `7thSemProject.py`, `Cnn_Torch.py`, `Cnn_Algorithm.py`, `Algorithm_accuracy.py` and `Data_Visulization.py`. Removes the hardcoded `D://python//Flask-2/...` paths.
- `Deplolyment_Using_Streamlit.py` and `Output_Visualization.py` resolve the metrics CSVs relative to their own directory instead of an absolute Windows path.
- The Streamlit dashboard imports the classical-baseline results defensively, so the app loads without a dataset present.

### Fixed

- `Deplolyment_Using_Streamlit.py` loaded `CNN_metrics.csv` into `ann_history`; it now loads `ANN_metrics.csv`.
- `Algorithm_accuracy.py` computed SVM error from the logistic-regression predictions (`y_pred2`); it now uses `y_pred3`.

### Security
