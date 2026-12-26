import re
import random
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, ConfusionMatrixDisplay)

SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", DEVICE)

def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # deterministic GPU algorithms, so re-running the same code gives the same numbers
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

from IPython.display import display

from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
ATTR_PATH = DATA / "celeba" / "list_attr_celeba.csv"
IMG_DIR = DATA / "celeba" / "img_align_celeba" / "img_align_celeba"
SUBSET_PATH = DATA / "benchmark" / "smile_subset.csv"
LANG_TRAIN_PATH = DATA / "benchmark" / "lang_train.csv"
LANG_TEST_PATH = DATA / "benchmark" / "lang_test.csv"


attributes = pd.read_csv(ATTR_PATH)
smile_subset = pd.read_csv(SUBSET_PATH)

print("CelebA attribute data shape:", attributes.shape)
print("Smile subset shape:", smile_subset.shape)

print("\nCelebA columns:")
print(attributes.columns.tolist())

print("\nSmile subset columns:")
print(smile_subset.columns.tolist())

print("\nFirst five CelebA smile labels:")
display(attributes[["image_id", "Smiling"]].head())

print("\nFirst five rows of the smile subset:")
display(smile_subset.head())

print(
    "\nOriginal values used for Smiling:",
    sorted(attributes["Smiling"].unique())
)

smile_df = smile_subset.merge(
    attributes[["image_id", "Smiling"]],
    on="image_id",
    how="left",
    validate="one_to_one"
)

missing_labels = smile_df["Smiling"].isna().sum()

print(
    "\nImages without a matching CelebA label:",
    missing_labels
)

if missing_labels > 0:
    raise ValueError(
        "Some images did not receive a smiling label."
    )

# CelebA uses 1 for smiling and -1 for not smiling

smile_df["smiling"] = (
    smile_df["Smiling"]
    .map({
        -1: 0,
         1: 1
    })
)

if smile_df["smiling"].isna().any():
    raise ValueError(
        "An unexpected Smiling value was found."
    )

smile_df["smiling"] = (
    smile_df["smiling"].astype(int)
)

smile_df = smile_df[
    ["image_id", "split", "smiling"]
].copy()

duplicate_images = (
    smile_df["image_id"].duplicated().sum()
)

print("Duplicate image IDs:", duplicate_images)

split_summary = (
    smile_df
    .groupby("split")
    .agg(
        number_of_images=("image_id", "size"),
        smiling_images=("smiling", "sum")
    )
    .reindex(["train", "val", "test"])
)

split_summary["not_smiling_images"] = (
    split_summary["number_of_images"]
    - split_summary["smiling_images"]
)

print("\nFinal split summary:")
display(split_summary)

label_distribution = pd.crosstab(
    smile_df["split"],
    smile_df["smiling"]
).reindex(["train", "val", "test"])

label_distribution = label_distribution.rename(
    columns={
        0: "Not smiling",
        1: "Smiling"
    }
)

print("\nLabel distribution:")
display(label_distribution)

expected_split_sizes = {
    "train": 6000,
    "val": 1000,
    "test": 2000
}

actual_split_sizes = (
    smile_df["split"].value_counts().to_dict()
)

assert actual_split_sizes == expected_split_sizes
assert len(smile_df) == 9000
assert duplicate_images == 0
assert missing_labels == 0

print(
    "\nchecks passed."
)

print("\nFirst five rows of smile_df:")
display(smile_df.head())

class SmileDataset(Dataset):
    """This dataset returns one transformed image and its smiling label."""

    def __init__(self, frame, img_dir, transform):

        self.frame = frame.reset_index(drop=True).copy()

        self.img_dir = Path(img_dir)

        self.transform = transform

    def __len__(self):

        return len(self.frame)

    def __getitem__(self, i):

        row = self.frame.iloc[i]

        image_path = self.img_dir / row["image_id"]

        image = Image.open(image_path).convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        # CrossEntropyLoss requires the class label to be a long integer
        label = torch.tensor(
            int(row["smiling"]),
            dtype=torch.long
        )

        return image, label

sample_images, sample_labels = next(iter(train_loader))

number_to_show = 12

fig, axes = plt.subplots(
    3,
    4,
    figsize=(12, 10)
)

for index, ax in enumerate(axes.flat):
    image = sample_images[index].cpu()

    image = (image * 0.5) + 0.5

    # Matplotlib expects the colour channel to be the final dimension
    image = image.permute(1, 2, 0).numpy()
    image = np.clip(image, 0, 1)

    label = int(sample_labels[index].item())
    label_name = "Smiling" if label == 1 else "Not smiling"

    ax.imshow(image)
    ax.set_title(
        f"Label: {label} ({label_name})",
        fontsize=11
    )
    ax.axis("off")

fig.suptitle(
    "Examples of Transformed CelebA Training Images",
    fontsize=16
)

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.show()

class SmileCNN(nn.Module):
    """This CNN receives a batch of face images and returns two logits per image."""

    def __init__(self):
        super().__init__()

        # The first block learns simple features such as edges and colour changes
        self.features = nn.Sequential(
            nn.Conv2d(
                in_channels=3,
                out_channels=32,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),

            # The second block learns more detailed facial patterns
            nn.Conv2d(
                in_channels=32,
                out_channels=64,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),

            # The third block learns higher-level features related to smiling
            nn.Conv2d(
                in_channels=64,
                out_channels=128,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),

            nn.AdaptiveAvgPool2d((4, 4))
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(
                128 * 4 * 4,
                128
            ),
            nn.ReLU(),
            nn.Dropout(p=0.40),
            nn.Linear(
                128,
                2
            )
        )

    def forward(self, x):

        x = self.features(x)

        logits = self.classifier(x)

        return logits
        ...

sample_model = SmileCNN().to(DEVICE)

print(sample_model)

total_parameters = sum(
    parameter.numel()
    for parameter in sample_model.parameters()
)

trainable_parameters = sum(
    parameter.numel()
    for parameter in sample_model.parameters()
    if parameter.requires_grad
)

print("\nTotal model parameters:", total_parameters)
print("Trainable model parameters:", trainable_parameters)

# This checks that the model returns two scores for every image

example_images = torch.randn(
    4,
    3,
    64,
    64
).to(DEVICE)

sample_model.eval()

with torch.no_grad():
    example_logits = sample_model(example_images)

print("\nExample input shape:", example_images.shape)
print("CNN output shape:", example_logits.shape)
print("\nExample logits:")
print(example_logits)

assert example_logits.shape == (4, 2)

print(
    "\nThe CNN architecture check passed successfully."
)

def run_epoch(model, loader, loss_fn, optimizer=None):
    """One pass over loader. Trains if optimizer is given, otherwise only evaluates.
    Returns (average loss per example, accuracy)."""
    """
    I make one complete pass through a data loader.

    If an optimizer is provided, the model is trained.
    Without an optimizer, the model is only evaluated.

    The function returns the average loss per image and accuracy.
    """

    is_training = optimizer is not None

    if is_training:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    total_correct = 0
    total_examples = 0

    for images, labels in loader:

        images = images.to(
            DEVICE,
            non_blocking=True
        )

        labels = labels.to(
            DEVICE,
            non_blocking=True
        )

        if is_training:
            optimizer.zero_grad()

        # Gradients are unnecessary during validation and testing
        with torch.set_grad_enabled(is_training):
            logits = model(images)
            loss = loss_fn(logits, labels)

            if is_training:
                loss.backward()
                optimizer.step()

        batch_size = images.size(0)

        total_loss += loss.item() * batch_size
        total_examples += batch_size

        # The class with the highest logit becomes the prediction
        predictions = logits.argmax(dim=1)

        total_correct += (
            predictions == labels
        ).sum().item()

    average_loss = total_loss / total_examples
    accuracy = total_correct / total_examples

    return average_loss, accuracy

set_seed()

model = SmileCNN().to(DEVICE)

loss_fn = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

# Early stopping prevents unnecessary training after validation stops improving

maximum_epochs = 15
patience = 4

history = {
    "train_loss": [],
    "val_loss": [],
    "train_accuracy": [],
    "val_accuracy": []
}

best_state = None
best_epoch = 0
best_val_accuracy = -1.0
epochs_without_improvement = 0

print("Training device:", DEVICE)
print("Maximum epochs:", maximum_epochs)
print("Early-stopping patience:", patience)
print()

for epoch in range(1, maximum_epochs + 1):

    train_loss, train_accuracy = run_epoch(
        model=model,
        loader=train_loader,
        loss_fn=loss_fn,
        optimizer=optimizer
    )

    val_loss, val_accuracy = run_epoch(
        model=model,
        loader=val_loader,
        loss_fn=loss_fn
    )

    history["train_loss"].append(train_loss)
    history["val_loss"].append(val_loss)
    history["train_accuracy"].append(train_accuracy)
    history["val_accuracy"].append(val_accuracy)

    print(
        f"Epoch {epoch:02d}/{maximum_epochs} | "
        f"Train loss: {train_loss:.4f} | "
        f"Train accuracy: {train_accuracy:.4f} | "
        f"Validation loss: {val_loss:.4f} | "
        f"Validation accuracy: {val_accuracy:.4f}"
    )

    if val_accuracy > best_val_accuracy:

        best_val_accuracy = val_accuracy
        best_epoch = epoch
        epochs_without_improvement = 0

        # of any later changes made during training
        best_state = {
            name: parameter.detach().cpu().clone()
            for name, parameter in model.state_dict().items()
        }

        print(
            "  New best validation model saved."
        )

    else:
        epochs_without_improvement += 1

    if epochs_without_improvement >= patience:
        print(
            f"\nEarly stopping applied after epoch {epoch}."
        )
        break

if best_state is None:
    raise RuntimeError(
        "No best model was saved during training."
    )

model.load_state_dict(best_state)
model = model.to(DEVICE)

print("\nTraining completed.")
print("Best epoch:", best_epoch)
print(
    "Best validation accuracy:",
    f"{best_val_accuracy:.4f}"
)

history_df = pd.DataFrame(history)

history_df.index = np.arange(
    1,
    len(history_df) + 1
)

history_df.index.name = "epoch"

print("\nTraining history:")
display(history_df)

epochs_completed = history_df.index

fig, axes = plt.subplots(
    1,
    2,
    figsize=(14, 5)
)

# Loss curves

axes[0].plot(
    epochs_completed,
    history_df["train_loss"],
    marker="o",
    label="Training loss"
)

axes[0].plot(
    epochs_completed,
    history_df["val_loss"],
    marker="o",
    label="Validation loss"
)

axes[0].axvline(
    best_epoch,
    color="black",
    linestyle="--",
    label=f"Best epoch = {best_epoch}"
)

axes[0].set_title(
    "CNN Training and Validation Loss"
)

axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Cross-entropy loss")
axes[0].legend()
axes[0].grid(alpha=0.30)

# Accuracy curves

axes[1].plot(
    epochs_completed,
    history_df["train_accuracy"],
    marker="o",
    label="Training accuracy"
)

axes[1].plot(
    epochs_completed,
    history_df["val_accuracy"],
    marker="o",
    label="Validation accuracy"
)

axes[1].axvline(
    best_epoch,
    color="black",
    linestyle="--",
    label=f"Best epoch = {best_epoch}"
)

axes[1].set_title(
    "CNN Training and Validation Accuracy"
)

axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Accuracy")
axes[1].set_ylim(0, 1)
axes[1].legend()
axes[1].grid(alpha=0.30)

plt.tight_layout()

plt.savefig(
    "question4_training_curves.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

model.load_state_dict(best_state)
model = model.to(DEVICE)
model.eval()

y_true = []
y_pred = []

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(
            DEVICE,
            non_blocking=True
        )

        logits = model(images)

        predictions = logits.argmax(dim=1)

        y_true.extend(
            labels.cpu().numpy()
        )

        y_pred.extend(
            predictions.cpu().numpy()
        )

y_true = np.array(y_true)
y_pred = np.array(y_pred)

# Precision, recall and F1 treat smiling as the positive class

test_accuracy = accuracy_score(
    y_true,
    y_pred
)

test_precision = precision_score(
    y_true,
    y_pred,
    pos_label=1,
    zero_division=0
)

test_recall = recall_score(
    y_true,
    y_pred,
    pos_label=1,
    zero_division=0
)

test_f1 = f1_score(
    y_true,
    y_pred,
    pos_label=1,
    zero_division=0
)

test_metrics = pd.DataFrame({
    "Metric": [
        "Accuracy",
        "Precision",
        "Recall",
        "F1 score"
    ],
    "Value": [
        test_accuracy,
        test_precision,
        test_recall,
        test_f1
    ]
})

print("Test-set evaluation results:")
display(test_metrics.style.format({
    "Value": "{:.4f}"
}))

print(
    f"Test accuracy: {test_accuracy:.4f} "
    f"({test_accuracy * 100:.2f}%)"
)

print(
    f"Test precision: {test_precision:.4f}"
)

print(
    f"Test recall: {test_recall:.4f}"
)

print(
    f"Test F1 score: {test_f1:.4f}"
)

confusion = confusion_matrix(
    y_true,
    y_pred,
    labels=[0, 1]
)

display_matrix = ConfusionMatrixDisplay(
    confusion_matrix=confusion,
    display_labels=[
        "Not smiling",
        "Smiling"
    ]
)

fig, ax = plt.subplots(
    figsize=(7, 6)
)

display_matrix.plot(
    ax=ax,
    cmap="Blues",
    colorbar=False,
    values_format="d"
)

ax.set_title(
    "Confusion Matrix for the CelebA Test Set"
)

ax.set_xlabel("Predicted label")
ax.set_ylabel("Actual label")

plt.tight_layout()

plt.savefig(
    "question4_test_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

misclassified_indices = np.where(
    y_true != y_pred
)[0]

print(
    "Number of correctly classified test images:",
    int((y_true == y_pred).sum())
)

print(
    "Number of misclassified test images:",
    len(misclassified_indices)
)

# This helps me see the types of faces that were difficult for the CNN

number_to_show = min(
    8,
    len(misclassified_indices)
)

fig, axes = plt.subplots(
    2,
    4,
    figsize=(14, 7)
)

for position, ax in enumerate(axes.flat):

    if position < number_to_show:

        image_index = misclassified_indices[position]

        image, actual_label = test_ds[image_index]

        image = (image * 0.5) + 0.5

        image = (
            image
            .permute(1, 2, 0)
            .cpu()
            .numpy()
        )

        image = np.clip(
            image,
            0,
            1
        )

        predicted_label = int(
            y_pred[image_index]
        )

        actual_label = int(
            actual_label.item()
        )

        actual_name = (
            "Smiling"
            if actual_label == 1
            else "Not smiling"
        )

        predicted_name = (
            "Smiling"
            if predicted_label == 1
            else "Not smiling"
        )

        ax.imshow(image)

        ax.set_title(
            f"True: {actual_name}\n"
            f"Predicted: {predicted_name}",
            fontsize=10
        )

        ax.axis("off")

    else:
        ax.axis("off")

fig.suptitle(
    "Examples of Misclassified CelebA Test Images",
    fontsize=16
)

plt.tight_layout(
    rect=[0, 0, 1, 0.94]
)

plt.savefig(
    "question4_misclassified_images.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

assert len(y_true) == len(test_ds)
assert len(y_pred) == len(test_ds)
assert len(y_true) == 2000
assert set(np.unique(y_pred)).issubset({0, 1})

print(
    "\nevaluation checks passed."
)
