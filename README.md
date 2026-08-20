# DeepRadar Modulation Classification with LSTM + Multi-Head Attention

A PyTorch-based deep learning project for classifying radar signal/modulation classes using the **DeepRadar** dataset.

The model uses a 3-layer LSTM to extract temporal features from complex-valued radar signals represented by two channels, followed by multi-head attention and fully connected layers for 6-class classification.

## Dataset

The data used in this project comes from the Kaggle **DeepRadar** dataset:

**Source:** https://www.kaggle.com/datasets/khilian/deepradar

Please download the dataset from Kaggle and place the required `.mat` files in an accessible local directory.

The code expects the following files:

```text
X_train.mat
Y_train.mat
lbl_train.mat

X_test.mat
Y_test.mat
lbl_test.mat
```

### Expected data structure

The training signal data is expected to have a shape similar to:

```text
X_train:   (469200, 1024, 2)
Y_train:   (469200, 23)
lbl_train: (469200, 6)
```

The test files follow the corresponding structure.

- `X_*`: radar signal sequences with 1024 time samples and 2 input channels.
- `Y_*`: one-hot encoded class labels for the original 23 classes.
- `lbl_*`: metadata/identification information used for filtering, including class ID and SNR.

## Selected Classes

The original dataset contains 23 classes. This project selects six classes:

| Original Class ID | Output Class |
|---:|---|
| 1 | LFM |
| 5 | Costas |
| 9 | Barker |
| 16 | P_code |
| 22 | NM |
| 23 | Noise |

The code keeps only samples whose class ID is one of:

```python
allowed_classes = [1, 5, 9, 16, 22, 23]
```

The corresponding SNR range is restricted to:

```text
0 dB <= SNR <= 15 dB
```

After filtering, the training data is split into:

- 90% training
- 10% validation/test subset

using `train_test_split`.

The separate Kaggle test set is used by `test.py` for final evaluation.

## Model Architecture

The classifier is implemented in PyTorch as `SimpleLSTM`.

### 1. LSTM feature extractor

```text
Input
  ↓
3-layer LSTM
input size  = 2
hidden size = 256
dropout     = 0.2
```

The LSTM processes the complete sequence of length 1024.

### 2. Temporal feature sampling

The hidden representation is sampled at four points:

```text
25%
50%
75%
100%
```

Each selected 256-dimensional representation is passed through a fully connected layer:

```text
256 → 64
```

The four representations are concatenated:

```text
64 × 4 = 256 features
```

### 3. Attention module

The 256-dimensional representation is transformed into:

```text
Query
Key
Value
```

using separate fully connected layers.

A multi-head attention module is then applied:

```text
MultiheadAttention(
    embed_dim=64,
    num_heads=8
)
```

### 4. Classification head

The original concatenated representation is also projected to 64 dimensions and combined with the attention output.

Finally:

```text
64 → 6
```

produces the six class scores.

The current implementation applies `Softmax` to the output.

## Training

The training script:

1. Loads `X_train.mat`, `Y_train.mat`, and `lbl_train.mat`.
2. Filters the six selected classes.
3. Filters samples to SNR values from 0 to 15 dB.
4. Extracts the corresponding six columns from the original 23-class one-hot labels.
5. Splits the filtered data into training and holdout subsets.
6. Creates PyTorch `Dataset` and `DataLoader` objects.
7. Builds the LSTM + attention model.
8. Loads an optional previously saved checkpoint if available.
9. Optimizes the model using Adam.
10. Uses Cosine Annealing learning-rate scheduling.
11. Saves the best model according to holdout accuracy.

### Main training configuration

```text
Batch size:       128
Optimizer:        Adam
Initial LR:       0.002
Scheduler:        CosineAnnealingLR
T_max:            25
Minimum LR:       1e-7
Maximum epochs:   2000
LSTM layers:      3
LSTM hidden size: 256
Dropout:          0.2
Attention heads:  8
Number of classes: 6
```

The best checkpoint is saved as:

```text
best_model_attention.pth
```

## Evaluation

The test script:

1. Loads the separate test `.mat` files.
2. Applies the same class and SNR filtering.
3. Loads `best_model_attention.pth`.
4. Generates predictions.
5. Converts one-hot labels to class indices.
6. Calculates a normalized confusion matrix.
7. Displays the confusion matrix using the following labels:

```text
LFM
Costas
Barker
P_code
NM
Noise
```

The confusion matrix is normalized by predicted class:

```python
confusion_matrix(
    labels_list,
    preds_list,
    normalize="pred"
)
```

Therefore, the displayed values should be interpreted as the distribution of actual classes within each predicted class, rather than the usual row-normalized recall matrix.

## Project Structure

A recommended project structure is:

```text
DeepRadar-LSTM-Attention/
│
├── train.py
├── test.py
├── requirements.txt
├── README.md
│
├── data/
│   ├── X_train.mat
│   ├── Y_train.mat
│   ├── lbl_train.mat
│   ├── X_test.mat
│   ├── Y_test.mat
│   └── lbl_test.mat
│
└── models/
    └── best_model_attention.pth
```

The raw dataset files are intentionally not included in the Git repository because of their potentially large size and because they are distributed through Kaggle.

## Installation

### 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd DeepRadar-LSTM-Attention
```

### 2. Create a virtual environment

Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

Linux/macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Install PyTorch

For GPU acceleration, install the PyTorch build appropriate for your CUDA version and operating system from the official PyTorch installation instructions.

If CUDA/MPS is unavailable, the code automatically falls back to CPU.

## Data Paths

The original scripts contain local absolute paths such as:

```python
mat73.loadmat(r"...\X_train.mat")
```

Replace these paths with the location of your downloaded dataset.

For example:

```python
train_data = mat73.loadmat(
    r"D:\DeepRadar\data\X_train.mat"
)["X_train"]
```

and similarly for the remaining files.

The model checkpoint path must also be updated:

```python
model.load_state_dict(
    torch.load(r"...\best_model_attention.pth")
)
```

If training from scratch, remove or comment out the checkpoint-loading line.

## Running the Project

### Training

```bash
python train.py
```

The best-performing model will be saved as:

```text
best_model_attention.pth
```

### Testing

After a trained checkpoint is available:

```bash
python test.py
```

A normalized confusion matrix will be displayed.

## Hardware Acceleration

The code automatically selects the available device in the following order:

```text
CUDA GPU
   ↓
Apple MPS
   ↓
CPU
```

The selection logic is:

```python
if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"
```

Because the dataset is large and the LSTM operates on sequences of length 1024, GPU acceleration is strongly recommended.

## Important Notes

### Memory usage

The dataset contains hundreds of thousands of sequences, and the code converts the selected NumPy arrays into PyTorch tensors. Depending on the available RAM/VRAM, this can require substantial memory.

If memory becomes a problem, consider:

- reducing the batch size,
- using a subset of the data,
- loading data lazily instead of converting the complete dataset at once,
- moving tensors to the GPU only when needed.

### Checkpoint loading

The training script currently loads:

```text
best_model_attention.pth
```

before starting the training loop. This means the script is configured to continue from an existing checkpoint rather than necessarily starting from randomly initialized weights.

To train from scratch, remove/comment out the checkpoint loading line.

### Reproducibility

The current code does not explicitly set random seeds. Therefore, the train/test split and training results can vary between runs.

For reproducible experiments, consider setting seeds for:

```python
numpy
torch
train_test_split
```

and configuring the relevant deterministic CUDA settings when required.

### Loss function

The code uses:

```python
nn.CrossEntropyLoss(reduction="sum")
```

while the model returns Softmax probabilities.

For a standard PyTorch classification setup, it is generally preferable to return raw logits from the model and let `CrossEntropyLoss` internally handle the log-softmax operation. If reproducing the original experiment exactly, keep the current implementation unchanged.

### Scheduler

The code defines a `CosineAnnealingLR` scheduler and calls `scheduler.step()` inside the training process. If modifying the training loop, make sure the scheduler is stepped at the intended frequency (per epoch vs. per batch).

## Results

The main evaluation output is a confusion matrix for the six selected classes:

```text
LFM
Costas
Barker
P_code
NM
Noise
```

You can extend the evaluation script to report:

- Accuracy
- Precision
- Recall
- F1-score
- Per-class accuracy
- Macro F1
- Classification report
- Row-normalized confusion matrix

For example:

```python
from sklearn.metrics import classification_report

print(
    classification_report(
        labels_list,
        preds_list,
        target_names=[
            "LFM",
            "Costas",
            "Barker",
            "P_code",
            "NM",
            "Noise"
        ]
    )
)
```

## Citation / Dataset Attribution

The dataset used in this project is the **DeepRadar** dataset available through Kaggle:

https://www.kaggle.com/datasets/khilian/deepradar

Please follow the dataset owner's licensing and attribution requirements when redistributing or publishing results based on the dataset.

## License

This repository contains code for research/educational use. The licensing conditions of the original DeepRadar dataset are determined by the dataset provider and should be checked before redistribution.

## Author

**Amir Mohammad Heydari**

Deep learning project for radar signal/modulation classification using PyTorch, LSTM, and multi-head attention.
