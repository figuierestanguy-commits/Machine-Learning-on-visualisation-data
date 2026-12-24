# A small AlexNet-style CNN on Imagenette

This notebook is a scaled-down take on [AlexNet](https://papers.nips.cc/paper_files/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html) (Krizhevsky, Sutskever and Hinton, 2012), written in PyTorch and trained from scratch on a 10-class subset of ImageNet.

It is a learning project: the goal is to understand each step of an image classification pipeline, not to reproduce the paper's results.

**Result: 89.2% validation accuracy after 30 epochs, with about 0.95 million parameters.**

## Dataset

[Imagenette](https://github.com/fastai/imagenette), 160 px version (`imagenette-160.tgz`), added to the Kaggle notebook as the input "Imagenette 160 px".

The 10 classes are: tench, English springer, cassette player, chain saw, church, French horn, garbage truck, gas pump, golf ball and parachute. The validation set used here has 500 images (50 per class).

## Pipeline

1. **Extraction** of the archive into `/kaggle/temp`.
2. **Exploration**: display of a random batch of images.
3. **Preprocessing**: per-channel mean and standard deviation, computed on the training set only and applied to both sets.
   - Training: resize to 256, random 227×227 crop, random horizontal flip.
   - Validation: resize to 256, central 227×227 crop.
4. **Training** with mixed precision on GPU.
5. **Evaluation**: learning curves, classification report and confusion matrix.

## Model

| Layer | Output (channels × height × width) |
|---|---|
| Input | 3 × 227 × 227 |
| Conv 11×11, stride 4 | 48 × 55 × 55 |
| Max-pooling 3×3, stride 2 | 48 × 27 × 27 |
| Conv 5×5 | 128 × 27 × 27 |
| Max-pooling 3×3, stride 2 | 128 × 13 × 13 |
| Conv 3×3 | 192 × 13 × 13 |
| Conv 3×3 | 192 × 13 × 13 |
| Conv 3×3 | 128 × 13 × 13 |
| Max-pooling 3×3, stride 2 | 128 × 6 × 6 |
| Global average pooling | 128 × 1 × 1 |
| Dropout (0.2) and linear layer | 10 |

Each convolution is followed by batch normalization and ReLU.

### Main differences from AlexNet

| | AlexNet (2012) | This notebook |
|---|---|---|
| Classes | 1000 | 10 |
| Parameters | about 60 million | about 0.95 million |
| Normalization in the network | Local response normalization | Batch normalization |
| Classifier | 3 fully connected layers | Global average pooling and 1 linear layer |
| Optimizer | SGD with momentum | AdamW |
| Augmentation | Crops, flips, PCA colour changes | Crops and flips |

## Training settings

| Setting | Value |
|---|---|
| Loss | Cross-entropy |
| Optimizer | AdamW, learning rate 1e-3, weight decay 0.05 |
| Scheduler | Cosine annealing over 30 epochs |
| Batch size | 128 |
| Seed | 0 |

## Results

| | Training | Validation |
|---|---|---|
| Loss | 0.242 | 0.367 |
| Accuracy | 92.8% | 89.2% |

Training figures are averages over the last epoch, measured with augmentation and dropout active.

| Class | Precision | Recall | F1-score |
|---|---|---|---|
| tench | 0.920 | 0.920 | 0.920 |
| English springer | 0.961 | 0.980 | 0.970 |
| cassette player | 0.900 | 0.900 | 0.900 |
| chain saw | 0.825 | 0.940 | 0.879 |
| church | 0.837 | 0.820 | 0.828 |
| French horn | 0.896 | 0.860 | 0.878 |
| garbage truck | 0.885 | 0.920 | 0.902 |
| gas pump | 0.872 | 0.820 | 0.845 |
| golf ball | 0.911 | 0.820 | 0.863 |
| parachute | 0.922 | 0.940 | 0.931 |

### Limitations

- With 500 validation images, the uncertainty on the accuracy is about ±3 points.
- There is no separate test set.

## How to run

1. Open the notebook on Kaggle.
2. Add the Imagenette 160 px dataset with **Add Input**.
3. Enable a GPU in **Settings → Accelerator**.
4. Run all the cells in order.

Libraries used: PyTorch, torchvision, Matplotlib and scikit-learn.

The trained weights are saved to `/kaggle/working/model.pt`.

## Possible next steps

- Train for more epochs and compare.
- Add colour augmentation.
- Compare AdamW with SGD with momentum.
- Build the full AlexNet and compare it with this smaller model.
