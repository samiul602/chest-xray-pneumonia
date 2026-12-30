# Chest X-Ray Pneumonia Classification (PyTorch)

A learning project: classify chest X-rays as NORMAL or PNEUMONIA with a small CNN trained from scratch and with transfer learning (ResNet18). The main lesson came from the evaluation: a random validation split leaked patients between train and validation, which made fine-tuning look much better than it was.

> **Not a medical tool.** This is an educational experiment. The models are not validated for any clinical use.

**Live demo:** [chest-xray-pneumonia-test.streamlit.app](https://chest-xray-pneumonia-test.streamlit.app/) (upload an X-ray and compare two models; the app may take a moment to wake up if it has been idle).

## Dataset

[Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/paultimothymooney/chest-xray-pneumonia) from Kaggle (download it yourself; it is not in this repo).

| Split | NORMAL | PNEUMONIA |
|---|---|---|
| train (provided) | 1,341 | 3,875 |
| val (provided, 16 images, not used) | 8 | 8 |
| test | 234 | 390 |

- Train is about 74% pneumonia, test is about 62.5%. The class mix differs, so accuracy alone is misleading.
- Image sizes and color modes vary, so everything is resized to 224x224 and converted to 3 channels.
- The provided val set is too small to trust, so a validation set is carved out of train instead (see below).

## Project structure

```
chest-xray/
  common.py                 data loading, patient-grouped split, train/eval helpers
  01_*.ipynb                exploration + from-scratch CNN baseline
  02_transfer_learning.ipynb  ResNet18 head training, fine-tuning, error analysis
  models/                   saved weights (.pt), not committed
  data/                     train/ val/ test/ from Kaggle, not committed
```

## Setup

```bash
conda create -n torch-learn python=3.11 -y
conda activate torch-learn
pip install torch torchvision numpy pandas matplotlib scikit-learn jupyter pillow
```

Download the dataset and unzip it so that `data/train`, `data/val`, and `data/test` sit directly inside the project folder. Then:

```bash
cd chest-xray
jupyter notebook
```

Run `01_*.ipynb` first, then `02_transfer_learning.ipynb`. To try the demo app locally (needs the trained `.pt` files in `models/`):

```bash
streamlit run app.py
```

 Training runs on CPU: expect roughly 4 to 6 minutes per epoch for the SmallCNN and the frozen ResNet, and longer when fine-tuning.

## Method

- **Preprocessing:** resize to 224x224, ImageNet mean/std normalization, small random rotation (10 degrees) on train only. No horizontal flip, since the heart sits on the left side of the chest.
- **Class imbalance:** class-weighted cross-entropy (weights inversely proportional to class frequency).
- **Models:**
  1. `SmallCNN`: four conv blocks (Conv, BatchNorm, ReLU, MaxPool), global average pooling, one linear layer.
  2. `ResNet18 head`: ImageNet-pretrained backbone frozen, new 512 to 2 linear head (1,026 trainable parameters), Adam lr 1e-3.
  3. `ResNet18 fine-tuned`: also unfreezes `layer4` (lr 1e-4, head 1e-3), BatchNorm kept in eval mode.
- **Checkpointing:** best epoch by validation loss; test set scored once per model.
- **Validation split:** first a random stratified split, then a patient-grouped split (`StratifiedGroupKFold`) after finding the leak below.

## Results (test set, 624 images, threshold 0.5)

| Model | Val split | Acc | AUC | NORMAL recall | PNEUMONIA recall | Missed pneumonia | False alarms |
|---|---|---|---|---|---|---|---|
| SmallCNN | random | 0.859 | 0.933 | 0.744 | 0.928 | 28 | 60 |
| ResNet18 head | random | 0.883 | 0.953 | 0.739 | 0.969 | 12 | 61 |
| ResNet18 head (v2) | patient-grouped | 0.861 | 0.956 | 0.654 | 0.985 | 6 | 81 |
| ResNet18 fine-tuned | random | 0.785 | 0.959 | 0.432 | 0.997 | 1 | 133 |
| ResNet18 fine-tuned (v2) | patient-grouped | 0.827 | 0.967 | 0.543 | 0.997 | 1 | 107 |

Differences of one to two accuracy points are within noise on 624 images. Always predicting PNEUMONIA would score 62.5% accuracy on this test set.

## Key findings

1. **Transfer learning beat the from-scratch CNN** on both accuracy and AUC, and trained more stably.
2. **The first fine-tuning run looked great on validation (0.991 accuracy) but scored 0.785 on test.** Patient IDs in the filenames showed that 482 of 783 validation images came from patients who also appeared in train, so the model was rewarded for memorizing patients.
3. **Fixing the split helped but did not close the gap.** With a patient-grouped split, fine-tuned test accuracy rose from 0.785 to 0.827 and NORMAL recall from 0.43 to 0.54, but validation (0.975) still overestimates test performance.
4. **AUC kept improving (0.933, 0.953, 0.967)** while accuracy at the 0.5 cutoff did not. The fine-tuned models rank cases better but are overconfident toward PNEUMONIA on test images.
5. **The NORMAL class is the weak spot in every model** (recall 0.54 to 0.74). The most confident false alarms were slightly brighter images, with no visible letters, markers, or odd framing.

## Limitations

- **Distribution shift:** the test folder differs from the train folder (class mix, likely acquisition source). A validation set drawn from train cannot detect this. This is the most likely reason validation stays optimistic, but it was not directly tested.
- **Patient IDs are inferred from filenames.** Pneumonia files carry a `personN` ID. For NORMAL files, nearly every filename is its own ID (1,278 IDs for 1,341 images), so grouping cannot catch repeated normal patients if the filename does not encode them.
- **Train/test patient overlap was not verified.** 170 ID strings appear in both folders. This could be real overlap or a naming collision, and was not checked, so test numbers may be somewhat optimistic.
- **Threshold was not tuned.** A threshold chosen on validation would land near 0.5 because validation has no shift, and tuning on test would be leakage.
- **Brightness hypothesis untested:** a brightness comparison between false alarms and correctly classified normals was not run.
- The leaky-split ResNet18 head checkpoint was overwritten by a re-run; its results above come from the original run.
- Single runs, no repeated seeds, so no confidence intervals.

## Possible next steps

- Verify train/test patient overlap and report test results with overlapping IDs removed.
- Add brightness and contrast augmentation (`ColorJitter`) to reduce reliance on exposure.
- Repeat runs over several seeds, and compare against a model trained on a split that mimics the test distribution.
- Add Grad-CAM to inspect what regions drive predictions.
