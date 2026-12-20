# Real vs AI-Generated Image Detection (CIFAKE)

A lightweight CNN, trained from scratch, that tells real photographs apart from Stable Diffusion images. A hybrid **CNN-features + RBF-SVM** model reaches **97.07% test accuracy** (macro F1 0.9706) on the 20,000-image CIFAKE test set.

## Results

| Model | Val acc. | Test acc. | Macro F1 | False pos. (real → AI) | False neg. (AI → real) |
|---|---|---|---|---|---|
| **CNN features + SVM (RBF)** | **0.9700** | **0.9707** | **0.9706** | 304 | 283 |
| CNN, 50 epochs + early stopping | 0.9693 | 0.9694 | 0.9694 | 321 | 291 |
| CNN, 64 filters | 0.9681 | 0.9684 | 0.9683 | 399 | 234 |
| Baseline CNN | 0.9687 | 0.9677 | 0.9677 | 294 | 352 |
| CNN, batch size 32 | 0.9695 | 0.9659 | 0.9659 | 379 | 302 |
| CNN, SGD + momentum | 0.9631 | 0.9628 | 0.9628 | 470 | 273 |

All settings were chosen by validation accuracy. The test set was used only once, in the final comparison.

## Dataset

[CIFAKE: Real and AI-Generated Synthetic Images](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images) contains 120,000 RGB images at 32×32. The REAL images come from CIFAR-10, and the FAKE images were made with Stable Diffusion v1.4. Both classes are split 50/50.

| Split | Images |
|---|---|
| Train | 88,831 |
| Validation (stratified 10% of cleaned train) | 9,871 |
| Test | 20,000 |
| Removed (MD5 duplicates / train–test leakage) | 1,298 |

**Preprocessing**
- MD5-based de-duplication and removal of leaked test images
- Pixels rescaled to 0–1 by a `Rescaling(1/255)` layer inside the model
- "Safe" augmentation: horizontal flip and ±10% translation (reflect padding)

## Model

The baseline is a VGG-style CNN with **288,929 parameters (288,033 trainable, ~1.1 MB)**:

```
Input 32×32×3 → Augmentation → Rescaling
[Conv 3×3 → BN] ×2 (32)  → MaxPool
[Conv 3×3 → BN] ×2 (64)  → MaxPool
[Conv 3×3 → BN] ×2 (128) → MaxPool
GlobalAveragePooling → Dropout(0.3) → Dense(1, sigmoid)
```

Training uses Adam (lr 0.001), binary cross-entropy, batch size 128, up to 30 epochs, and early stopping on validation loss (patience 10, best weights restored).

**Hybrid model:** the trained CNN is cut after global average pooling to give 128-d features. These are standardised and fed to a scikit-learn `SVC`, which is fitted on a stratified 20,000-image subset. Linear, RBF, polynomial and sigmoid kernels were compared.

## Ablation studies

Each experiment changes one setting from the baseline.

| Experiment | Variants | Best (val acc.) |
|---|---|---|
| Optimizer | Adam, SGD (lr 0.001 / 0.01), SGD + momentum 0.9 | Adam 0.9687 |
| Epochs | 3, 50 without early stopping, 50 with early stopping | 50 + early stopping 0.9693 |
| Kernel / filters | 3×3, 5×5, 7×7 / 16, 32, 64 filters | 3×3, 32 filters 0.9687 |
| Batch / dropout / augmentation | 32, 128, 512 / 0, 0.3, 0.5 / none, safe, strong | Batch 32 0.9695 |
| SVM head | linear, RBF, poly, sigmoid | RBF 0.9700 |

**Key findings**
- Augmentation matters most: dropping it, or using strong rotation, zoom and contrast, costs about 2 points, because these erase the pixel-level generator artefacts the model relies on.
- Small 3×3 kernels beat 5×5 and 7×7. Doubling the filters to 64 adds 4× the parameters for no gain.
- Without early stopping, training accuracy reaches 98.9% while validation loss rises (overfitting).
- Batch size and dropout change accuracy by less than 0.2 points.
- 
## How to run

1. Download the dataset from Kaggle and extract it so the folder looks like this:
   ```
   CIFAKE/
   ├── train/{REAL,FAKE}
   └── test/{REAL,FAKE}
   ```
2. Install the dependencies:
   ```bash
   pip install tensorflow scikit-learn numpy pandas matplotlib tqdm
   ```
3. Open `model.ipynb` and run all cells.
   - **Locally:** keep `CIFAKE/` next to the notebook. Results are written to `results/`.
   - **Google Colab:** put the dataset at `MyDrive/CIFAKE`. Results go to `MyDrive/term-project/results`.

The first run reads all 120,000 images and caches them to `cifake.npz`. Later runs load that file in seconds. A GPU is strongly recommended, since each epoch takes about 20 s on a Colab GPU. Results are reproducible with seed 42.

Tested with TensorFlow 2.21.

## Limitations

- Only 32×32 images from a single generator (Stable Diffusion v1.4) were tested. Performance on high-resolution images or newer generators is unknown.
- Each configuration was trained once. Run-to-run variation is about ±0.2 points.
- SVM hyperparameters (C, gamma) were left at their defaults.


## References

- Bird, J. J., & Lotfi, A. (2024). CIFAKE: Image classification and explainable identification of AI-generated synthetic images. *IEEE Access*, 12, 15642–15650.
- Krizhevsky, A. (2009). Learning multiple layers of features from tiny images. University of Toronto.
