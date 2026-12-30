# AeroCalib

![AeroCalib logo](aerocalib-logo.png)

## Table of contents

- [Short description](#short-description)
- [Requirements](#requirements)
- [Dataset](#dataset)
- [Training](#training)
- [Prediction](#prediction)
- [Undistortion](#undistortion)
- [Documentation (Wiki)](#documentation-wiki)
- [Citation](#citation)

## Short description
We present a fully automatic deep learning-based approach that works with a single image of general scenes. The network **automatically estimates the intrinsic parameters of the camera** (focal length and distortion parameter) from a **general single input image**.

The project originally built upon an Inception-v3 backbone. It has since migrated to lighter, actively maintained backbones with automatic hyperparameter search via [Optuna](https://optuna.org/):

- **MobileNet** (frozen ImageNet backbone + regressor heads) — current default, trained with `optuna_train_regressor_dist_focal.py`.
- **ViT-B/16** (Vision Transformer, via TensorFlow Hub) — transformer variant, trained with `optuna_transformer_train_regressor_dist_focal.py`.

Both variants share the same dual-head regression design: one head predicts the normalized focal length, the other the normalized radial distortion coefficient, both in `[0, 1]` via a `sigmoid` output.

## Requirements
Current stack (see `network_training/Regression/Single_net/requirements.txt`):
- Python 3.10
- TensorFlow 2.9.1 / 2.10.1 (GPU build, CUDA 11.2 — see `CUDA_SETUP.md`)
- Optuna 3.0.3
- NumPy 1.24.2
- OpenCV (`opencv-python`)
- `tensorflow-hub` (only required for the ViT-B/16 variant)
- Environment managed with [`uv`](https://docs.astral.sh/uv/)

> Legacy scripts under `prediction/Regression/Single_net/legacy/` (`predict_regressor_dist_focal_to_textfile.py` and the InceptionV3-based variants) target the old Python 2.7 / Keras 2.1 / TensorFlow 1.4 stack and are kept for historical reference only.

## Dataset
Images must follow the naming convention `<prefix>_f_<focal>_d_<distortion>.jpg`, split into `train/` and `valid/` subfolders under a dataset root. Generation and splitting scripts are in `dataset/` (`continuous_dataset_generation*.py`, `discrete_dataset_generation*.py`, `split_dataset*.py`).

## Training
Training entry points live in `network_training/Regression/Single_net/`:

| Script | Backbone | Notes |
|---|---|---|
| `optuna_train_regressor_dist_focal.py` | MobileNet | Optuna search over learning rate, number of dense layers per head, dropout and loss function |
| `optuna_transformer_train_regressor_dist_focal.py` | ViT-B/16 (TF Hub) | Same search space, adapted batch size/LR range for the transformer; see `MANUAL_optuna_transformer.md` for the full execution manual |

Each Optuna trial saves **only the best weights** (`save_weights_only=True`), not a full model file — reconstruct the matching architecture before loading weights (see [Prediction](#prediction)).

## Prediction
Prediction entry point: [`prediction/Regression/Single_net/predict_regressor_dist_focal_v4.py`](prediction/Regression/Single_net/predict_regressor_dist_focal_v4.py).

Key points, replacing the inconsistencies of the legacy InceptionV3-era scripts:
- Reconstructs the **exact architecture** of the chosen backbone/trial and loads weights with `model.load_weights(...)` — never `load_model(...)` on a weights-only checkpoint.
- Applies the correct per-backbone preprocessing: `tensorflow.keras.applications.mobilenet.preprocess_input` for MobileNet, plain `/255` normalization for ViT.
- Accepts both labeled test images (`_f_<focal>_d_<dist>.jpg`, for evaluation) and real unlabeled images, and both `.jpg`/`.JPG` extensions.
- Denormalizes focal/distortion using the limits of the training run that produced the weights (`FOCAL_START=50`, `FOCAL_END=500`, `DIST_END=1.2` by default).
- Writes a detailed debug log **and** a clean `path focal xi` export file, ready for the MATLAB undistortion/correction step below.

## Undistortion
One way to qualitatively assess the accuracy of predicted parameters is to use those to undistort images that were used to predict the parameters. The [`undistortion`](undistortion) folder contains MATLAB code to undistort multiple images from a `.txt` file. The format of the `.txt` file is the following: 1st column contains `path to the image`, 2nd column is `focal length`, 3rd column is `distortion parameter`. Each row corresponds to a single image — this is exactly the format produced by the `results_matlab.txt` export described above. With a simple modification you can use it on a single image by giving direct path to it and predicted parameters. However, you need to change only `undist_from_txt.m` file, not the `undistSphIm.m`.

## Documentation (Wiki)
Extended documentation (installation, dataset preparation, training, evaluation, geometric correction, inference/prediction contract, known issues, references) is maintained in the project [Wiki](https://github.com/fabianofcn/AeroCalib/wiki).

## Citation
```
@article{nogueira2026analysis,
  title={Analysis of Bayesian Hyperparameter Optimization Results in Deep Neural Networks for Wide-Angle Camera Geometric Characterization},
  author={Nogueira, Fabiano da Cruz and Ferreira, Luan Orion de Oliveira Bar{\'a}una and Castro, Ruy Morgado de and Shiguemori, Elcio Hideiti},
  journal={Journal of Aerospace Technology and Management},
  volume={18},
  pages={e0226},
  year={2026},
  publisher={SciELO Brasil}
}
```
