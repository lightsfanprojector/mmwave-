import os
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix,
    classification_report
)

import torch
import torch.nn as nn
from torch.utils.data import (
    Dataset,
    DataLoader
)

from tqdm import tqdm

print("Current Directory:")
print(os.getcwd())

##############################################################################
# CONFIG
##############################################################################


BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

MODELS_DIR = os.path.join(
    BASE_DIR,
    "models"
)

os.makedirs(
    MODELS_DIR,
    exist_ok=True
)

DATASET_DIR = os.path.join(
    BASE_DIR,
    "dataset"
)

CLASSES = [
    "human",
    "noise"
]

BATCH_SIZE = 32
EPOCHS = 30
LEARNING_RATE = 1e-3

DEVICE = (
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print("Device:", DEVICE)

##############################################################################
# LOAD DATASET
##############################################################################

X = []
y = []

for class_idx, cls in enumerate(CLASSES):

    folder = os.path.join(
        DATASET_DIR,
        cls
    )

    count = 0

    for file in os.listdir(folder):

        if not file.endswith(".npy"):
            continue

        sample = np.load(
            os.path.join(
                folder,
                file
            )
        )

        X.append(sample)
        y.append(class_idx)

        count += 1

    print(
        f"{cls:10s}: {count}"
    )

print("Numpy Array: \n")

X = np.array(
    X,
    dtype=np.float32
)

X /= (
    np.max(X) + 1e-6
)

y = np.array(y)

print("\nDataset Shape:", X.shape)

##############################################################################
# SPLIT
##############################################################################

print("Train/Test Split: \n")

X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

##############################################################################
# DATASET
##############################################################################

class RadarDataset(Dataset):

    def __init__(
        self,
        X,
        y
    ):

        self.X = torch.tensor(
            X,
            dtype=torch.float32
        ).unsqueeze(1)

        self.y = torch.tensor(
            y,
            dtype=torch.long
        )

    def __len__(self):

        return len(self.X)

    def __getitem__(
        self,
        idx
    ):

        return (
            self.X[idx],
            self.y[idx]
        )

##############################################################################

train_loader = DataLoader(
    RadarDataset(
        X_train,
        y_train
    ),
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    RadarDataset(
        X_val,
        y_val
    ),
    batch_size=BATCH_SIZE
)

##############################################################################
# MODEL
##############################################################################

class DroneCNN(nn.Module):

    def __init__(self):

        super().__init__()

        self.features = nn.Sequential(

            nn.Conv2d(
                1,
                32,
                3,
                padding=1
            ),

            nn.ReLU(),

            nn.MaxPool2d(2),

            nn.Conv2d(
                32,
                64,
                3,
                padding=1
            ),

            nn.ReLU(),

            nn.MaxPool2d(2),

            nn.Conv2d(
                64,
                128,
                3,
                padding=1
            ),

            nn.ReLU(),

            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Linear(
                128 * 8 * 8,
                256
            ),

            nn.ReLU(),

            nn.Dropout(0.3),

            nn.Linear(
                256,
                len(CLASSES)
            )
        )

    def forward(
        self,
        x
    ):

        x = self.features(x)

        return self.classifier(x)

##############################################################################

model = DroneCNN().to(
    DEVICE
)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

##############################################################################
# TRAIN
##############################################################################

best_acc = 0

train_acc_history = []
val_acc_history = []

for epoch in range(EPOCHS):

    model.train()

    running_loss = 0
    correct = 0
    total = 0

    pbar = tqdm(
        train_loader,
        desc=f"Epoch {epoch+1}/{EPOCHS}"
    )

    for X_batch, y_batch in pbar:

        X_batch = X_batch.to(
            DEVICE
        )

        y_batch = y_batch.to(
            DEVICE
        )

        optimizer.zero_grad()

        outputs = model(
            X_batch
        )

        loss = criterion(
            outputs,
            y_batch
        )

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

        preds = torch.argmax(
            outputs,
            dim=1
        )

        correct += (
            preds == y_batch
        ).sum().item()

        total += y_batch.size(0)

        pbar.set_postfix(
            loss=f"{loss.item():.4f}"
        )

    train_acc = correct / total

    ##########################################################################
    # VALIDATION
    ##########################################################################

    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():

        for X_batch, y_batch in val_loader:

            X_batch = X_batch.to(
                DEVICE
            )

            y_batch = y_batch.to(
                DEVICE
            )

            outputs = model(
                X_batch
            )

            preds = torch.argmax(
                outputs,
                dim=1
            )

            correct += (
                preds == y_batch
            ).sum().item()

            total += y_batch.size(0)

    val_acc = correct / total

    train_acc_history.append(
        train_acc
    )

    val_acc_history.append(
        val_acc
    )

    print(
        f"\nTrain Acc: {train_acc:.4f}"
        f" | Val Acc: {val_acc:.4f}"
    )

    ##########################################################################
    # SAVE BEST MODEL
    ##########################################################################

    if val_acc > best_acc:

        best_acc = val_acc

        torch.save(
            model.state_dict(),
            os.path.join(
                MODELS_DIR,
                "drone_classifier.pth"
            )
        )

        print(
            "Saved Best Model"
        )

##############################################################################
# LOAD BEST MODEL
##############################################################################

model.load_state_dict(
    torch.load(
        "models/drone_classifier.pth"
    )
)

##############################################################################
# CONFUSION MATRIX
##############################################################################

all_preds = []
all_labels = []

model.eval()

with torch.no_grad():

    for X_batch, y_batch in val_loader:

        outputs = model(
            X_batch.to(
                DEVICE
            )
        )

        preds = torch.argmax(
            outputs,
            dim=1
        )

        all_preds.extend(
            preds.cpu().numpy()
        )

        all_labels.extend(
            y_batch.numpy()
        )

##############################################################################

print(
    classification_report(
        all_labels,
        all_preds,
        target_names=CLASSES
    )
)

cm = confusion_matrix(
    all_labels,
    all_preds
)

plt.figure(
    figsize=(6,6)
)

plt.imshow(cm)

plt.colorbar()

plt.xticks(
    range(len(CLASSES)),
    CLASSES
)

plt.yticks(
    range(len(CLASSES)),
    CLASSES
)

plt.title(
    "Confusion Matrix"
)

plt.tight_layout()

plt.savefig(
    "models/confusion_matrix.png"
)

##############################################################################
# TRAINING CURVES
##############################################################################

plt.figure()

plt.plot(
    train_acc_history,
    label="Train"
)

plt.plot(
    val_acc_history,
    label="Validation"
)

plt.title(
    "Accuracy"
)

plt.xlabel(
    "Epoch"
)

plt.ylabel(
    "Accuracy"
)

plt.legend()

plt.savefig(
    "models/training_curves.png"
)

plt.show()

print(
    f"\nBest Validation Accuracy: "
    f"{best_acc:.4f}"
)