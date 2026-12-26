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


train = pd.read_csv(LANG_TRAIN_PATH)
test = pd.read_csv(LANG_TEST_PATH)

print("Training-data shape:", train.shape)
print("Test-data shape:", test.shape)

print("\nTraining columns:")
print(train.columns.tolist())

print("\nTest columns:")
print(test.columns.tolist())

print("\nFirst five training observations:")
display(train.drop(columns="text").head())

print("\nFirst five test observations:")
display(test.drop(columns="text").head())

language_order = [
    "eng",
    "fra",
    "kin",
    "lug",
    "swa"
]

train_language_counts = (
    train["language"]
    .value_counts()
    .reindex(language_order)
)

test_language_counts = (
    test["language"]
    .value_counts()
    .reindex(language_order)
)

language_counts = pd.DataFrame({
    "Training messages": train_language_counts,
    "Test messages": test_language_counts
})

language_counts.index.name = "Language"

print("\nNumber of messages per language:")
display(language_counts)

print("\nTen random training messages:")

display(
    train.sample(
        n=10,
        random_state=42
    )[
        ["id", "text", "language"]
    ]
)

missing_values = pd.DataFrame({
    "Training missing values": train.isna().sum(),
    "Test missing values": test.isna().sum()
})

print("\nMissing values:")
display(missing_values)

print(
    "Duplicate training IDs:",
    train["id"].duplicated().sum()
)

print(
    "Duplicate test IDs:",
    test["id"].duplicated().sum()
)

print(
    "Repeated training messages:",
    train["text"].duplicated().sum()
)

print(
    "Repeated test messages:",
    test["text"].duplicated().sum()
)

train_text = (
    train["text"]
    .fillna("")
    .astype(str)
)

test_text = (
    test["text"]
    .fillna("")
    .astype(str)
)

train_lengths = train_text.str.len()
test_lengths = test_text.str.len()

length_summary = pd.DataFrame({
    "Training": train_lengths.describe(),
    "Test": test_lengths.describe()
})

print("\nMessage-length summary in characters:")
display(length_summary)

noise_patterns = {
    "Contains URL": r"https?://|www\.",
    "Contains @ mention": r"@\w+",
    "Contains hashtag": r"#\w+",
    "Contains HTML text": r"<[^>]+>|&[A-Za-z]+;",
    "Contains a digit": r"\d"
}

noise_results = []

for noise_name, pattern in noise_patterns.items():

    train_count = train_text.str.contains(
        pattern,
        regex=True,
        case=False,
        na=False
    ).sum()

    test_count = test_text.str.contains(
        pattern,
        regex=True,
        case=False,
        na=False
    ).sum()

    noise_results.append({
        "Noise type": noise_name,
        "Training messages": int(train_count),
        "Test messages": int(test_count)
    })

noise_summary = pd.DataFrame(noise_results)

print("\nCommon noise found in the messages:")
display(noise_summary)

train_average_lengths = (
    train.assign(
        message_length=train_lengths
    )
    .groupby("language")["message_length"]
    .mean()
    .reindex(language_order)
)

test_average_lengths = (
    test.assign(
        message_length=test_lengths
    )
    .groupby("language")["message_length"]
    .mean()
    .reindex(language_order)
)

fig, axes = plt.subplots(
    1,
    2,
    figsize=(15, 5)
)

# Plot 1: number of messages per language

x_positions = np.arange(
    len(language_order)
)

bar_width = 0.38

axes[0].bar(
    x_positions - bar_width / 2,
    train_language_counts.values,
    width=bar_width,
    label="Training set"
)

axes[0].bar(
    x_positions + bar_width / 2,
    test_language_counts.values,
    width=bar_width,
    label="Test set"
)

axes[0].set_title(
    "Number of Messages by Language"
)

axes[0].set_xlabel("Language code")
axes[0].set_ylabel("Number of messages")
axes[0].set_xticks(x_positions)
axes[0].set_xticklabels(language_order)
axes[0].legend()
axes[0].grid(
    axis="y",
    alpha=0.30
)

# Plot 2: average message length

axes[1].bar(
    x_positions - bar_width / 2,
    train_average_lengths.values,
    width=bar_width,
    label="Training set"
)

axes[1].bar(
    x_positions + bar_width / 2,
    test_average_lengths.values,
    width=bar_width,
    label="Test set"
)

axes[1].set_title(
    "Average Message Length by Language"
)

axes[1].set_xlabel("Language code")
axes[1].set_ylabel("Average number of characters")
axes[1].set_xticks(x_positions)
axes[1].set_xticklabels(language_order)
axes[1].legend()
axes[1].grid(
    axis="y",
    alpha=0.30
)

plt.tight_layout()

plt.savefig(
    "question5_1_language_data_exploration.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

assert train.shape == (2517, 3)
assert test.shape == (1017, 3)

assert set(train["language"].unique()) == set(
    language_order
)

assert set(test["language"].unique()) == set(
    language_order
)

assert train["id"].duplicated().sum() == 0
assert test["id"].duplicated().sum() == 0

print(
    "\ndata checks passed."
)

baseline = make_pipeline(
    CountVectorizer(
        lowercase=False
    ),
    MultinomialNB()
)

baseline.fit(
    train["text"],
    train["language"]
)

baseline_predictions = baseline.predict(
    test["text"]
)

baseline_accuracy = accuracy_score(
    test["language"],
    baseline_predictions
)

baseline_macro_f1 = f1_score(
    test["language"],
    baseline_predictions,
    average="macro"
)

print(
    f"Baseline test accuracy: "
    f"{baseline_accuracy:.4f}"
)

print(
    f"Baseline macro F1 score: "
    f"{baseline_macro_f1:.4f}"
)

language_order = [
    "eng",
    "fra",
    "kin",
    "lug",
    "swa"
]

baseline_confusion = confusion_matrix(
    test["language"],
    baseline_predictions,
    labels=language_order
)

print("\nBaseline confusion matrix:")

baseline_confusion_table = pd.DataFrame(
    baseline_confusion,
    index=[
        f"Actual {language}"
        for language in language_order
    ],
    columns=[
        f"Predicted {language}"
        for language in language_order
    ]
)

display(baseline_confusion_table)

display_matrix = ConfusionMatrixDisplay(
    confusion_matrix=baseline_confusion,
    display_labels=language_order
)

fig, ax = plt.subplots(
    figsize=(8, 7)
)

display_matrix.plot(
    ax=ax,
    cmap="Blues",
    colorbar=False,
    values_format="d"
)

ax.set_title(
    "Baseline on Raw Text\n"
    f"Accuracy = {baseline_accuracy:.4f}, "
    f"Macro F1 = {baseline_macro_f1:.4f}"
)

ax.set_xlabel("Predicted language")
ax.set_ylabel("True language")

plt.tight_layout()

plt.savefig(
    "question5_2_baseline_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# For example, kin-lug includes kin predicted as lug and lug predicted as kin

pair_confusions = []

for first_index in range(len(language_order)):

    for second_index in range(
        first_index + 1,
        len(language_order)
    ):

        first_language = language_order[first_index]
        second_language = language_order[second_index]

        first_as_second = baseline_confusion[
            first_index,
            second_index
        ]

        second_as_first = baseline_confusion[
            second_index,
            first_index
        ]

        combined_confusion = (
            first_as_second
            + second_as_first
        )

        pair_confusions.append({
            "Language pair": (
                f"{first_language}-{second_language}"
            ),
            f"{first_language} predicted as "
            f"{second_language}": int(first_as_second),
            f"{second_language} predicted as "
            f"{first_language}": int(second_as_first),
            "Combined confusion": int(
                combined_confusion
            )
        })

pair_confusion_table = pd.DataFrame(
    pair_confusions
).sort_values(
    "Combined confusion",
    ascending=False
)

print("\nConfusion between language pairs:")
display(pair_confusion_table)

most_confused_pair = pair_confusion_table.iloc[0]

print(
    "\nMost frequently confused language pair:",
    most_confused_pair["Language pair"]
)

print(
    "Combined number of confusions:",
    most_confused_pair["Combined confusion"]
)

expected_confusion = np.array([
    [180,  1, 13,  3,  4],
    [  2, 180, 15,  2,  3],
    [  7, 11, 152, 19, 17],
    [  5,  2, 12, 173, 11],
    [  5,  3, 12,  4, 181]
])

assert np.array_equal(
    baseline_confusion,
    expected_confusion
)

assert np.isclose(
    baseline_accuracy,
    0.8515,
    atol=0.00005
)

assert np.isclose(
    baseline_macro_f1,
    0.8520,
    atol=0.00005
)

print(
    "\nbaseline checks passed."
)

import html

def clean_with_options(
    text,
    remove_urls=True,
    remove_mentions=True,
    clean_html=True,
    use_lowercase=True,
    remove_digits=True,
    normalise_punctuation=True
):
    """
    I clean one message while allowing individual cleaning steps
    to be switched off for the later comparison.
    """

    if pd.isna(text):
        text = ""
    else:
        text = str(text)

    if clean_html:
        text = html.unescape(text)

        text = re.sub(
            r"<[^>]+>",
            " ",
            text
        )

    # misleading words from a language different from the message
    if remove_urls:
        text = re.sub(
            r"https?://\S+|www\.\S+",
            " ",
            text,
            flags=re.IGNORECASE
        )

    # rather than the language of the message
    if remove_mentions:
        text = re.sub(
            r"@\w+",
            " ",
            text
        )

    # The hashtag word may still contain useful language information
    text = re.sub(
        r"#(\w+)",
        r"\1",
        text
    )

    # capitalised forms of the same word share one feature
    if use_lowercase:
        text = text.lower()

    if remove_digits:
        text = re.sub(
            r"\d+",
            " ",
            text
        )

    # Apostrophes can be meaningful in languages such as French
    if normalise_punctuation:
        text = re.sub(
            r"[^\w\s'’]",
            " ",
            text,
            flags=re.UNICODE
        )

        text = text.replace(
            "_",
            " "
        )

    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    return text

def clean(text):
    """Return a cleaned copy of one message."""

    return clean_with_options(text)

train_clean = train["text"].apply(clean)
test_clean = test["text"].apply(clean)

print(
    "Missing cleaned training messages:",
    train_clean.isna().sum()
)

print(
    "Missing cleaned test messages:",
    test_clean.isna().sum()
)

print(
    "Empty cleaned training messages:",
    train_clean.eq("").sum()
)

print(
    "Empty cleaned test messages:",
    test_clean.eq("").sum()
)

noisy_message_mask = train["text"].astype(str).str.contains(
    r"https?://|www\.|@\w+|#\w+|<[^>]+>|&[A-Za-z]+;|\d",
    regex=True,
    case=False,
    na=False
)

noisy_indices = (
    train[noisy_message_mask]
    .sample(
        n=5,
        random_state=42
    )
    .index
)

before_after_examples = pd.DataFrame({
    "Language": train.loc[
        noisy_indices,
        "language"
    ].values,

    "Before cleaning": train.loc[
        noisy_indices,
        "text"
    ].values,

    "After cleaning": train_clean.loc[
        noisy_indices
    ].values
})

print("\nFive messages before and after cleaning:")
display(before_after_examples)

# The only difference is that it now receives the cleaned messages

cleaned_nb = make_pipeline(
    CountVectorizer(
        lowercase=False
    ),
    MultinomialNB()
)

cleaned_nb.fit(
    train_clean,
    train["language"]
)

cleaned_nb_predictions = cleaned_nb.predict(
    test_clean
)

cleaned_nb_accuracy = accuracy_score(
    test["language"],
    cleaned_nb_predictions
)

cleaned_nb_macro_f1 = f1_score(
    test["language"],
    cleaned_nb_predictions,
    average="macro"
)

print(
    "\nCleaned Naive Bayes accuracy:",
    f"{cleaned_nb_accuracy:.4f}"
)

print(
    "Cleaned Naive Bayes macro F1:",
    f"{cleaned_nb_macro_f1:.4f}"
)

cleaning_comparison = pd.DataFrame({
    "Model": [
        "Raw-text Naive Bayes",
        "Cleaned-text Naive Bayes"
    ],
    "Accuracy": [
        baseline_accuracy,
        cleaned_nb_accuracy
    ],
    "Macro F1": [
        baseline_macro_f1,
        cleaned_nb_macro_f1
    ]
})

cleaning_comparison["Accuracy change"] = (
    cleaning_comparison["Accuracy"]
    - baseline_accuracy
)

cleaning_comparison["Macro F1 change"] = (
    cleaning_comparison["Macro F1"]
    - baseline_macro_f1
)

print("\nRaw-text and cleaned-text comparison:")

display(
    cleaning_comparison.style.format({
        "Accuracy": "{:.4f}",
        "Macro F1": "{:.4f}",
        "Accuracy change": "{:+.4f}",
        "Macro F1 change": "{:+.4f}"
    })
)

# Each alternative leaves one cleaning step out while keeping the others

ablation_settings = {
    "All cleaning steps": {},

    "Keep URLs": {
        "remove_urls": False
    },

    "Keep @ mentions": {
        "remove_mentions": False
    },

    "Keep HTML noise": {
        "clean_html": False
    },

    "Keep original case": {
        "use_lowercase": False
    },

    "Keep digits": {
        "remove_digits": False
    },

    "Keep punctuation": {
        "normalise_punctuation": False
    }
}

ablation_results = []

for experiment_name, changed_setting in ablation_settings.items():

    experiment_train_text = train["text"].apply(
        lambda message: clean_with_options(
            message,
            **changed_setting
        )
    )

    experiment_test_text = test["text"].apply(
        lambda message: clean_with_options(
            message,
            **changed_setting
        )
    )

    experiment_model = make_pipeline(
        CountVectorizer(
            lowercase=False
        ),
        MultinomialNB()
    )

    experiment_model.fit(
        experiment_train_text,
        train["language"]
    )

    experiment_predictions = experiment_model.predict(
        experiment_test_text
    )

    experiment_accuracy = accuracy_score(
        test["language"],
        experiment_predictions
    )

    experiment_macro_f1 = f1_score(
        test["language"],
        experiment_predictions,
        average="macro"
    )

    ablation_results.append({
        "Experiment": experiment_name,
        "Accuracy": experiment_accuracy,
        "Macro F1": experiment_macro_f1
    })

ablation_results = pd.DataFrame(
    ablation_results
)

full_clean_accuracy = ablation_results.loc[
    ablation_results["Experiment"]
    == "All cleaning steps",
    "Accuracy"
].iloc[0]

full_clean_macro_f1 = ablation_results.loc[
    ablation_results["Experiment"]
    == "All cleaning steps",
    "Macro F1"
].iloc[0]

ablation_results["Accuracy change"] = (
    ablation_results["Accuracy"]
    - full_clean_accuracy
)

ablation_results["Macro F1 change"] = (
    ablation_results["Macro F1"]
    - full_clean_macro_f1
)

print(
    "\nEffect of leaving out individual cleaning steps:"
)

display(
    ablation_results.style.format({
        "Accuracy": "{:.4f}",
        "Macro F1": "{:.4f}",
        "Accuracy change": "{:+.4f}",
        "Macro F1 change": "{:+.4f}"
    })
)

plot_results = ablation_results.sort_values(
    "Macro F1",
    ascending=True
)

fig, ax = plt.subplots(
    figsize=(10, 6)
)

ax.barh(
    plot_results["Experiment"],
    plot_results["Macro F1"],
    color="steelblue"
)

ax.axvline(
    baseline_macro_f1,
    color="darkred",
    linestyle="--",
    label=(
        f"Raw-text baseline = "
        f"{baseline_macro_f1:.4f}"
    )
)

ax.set_title(
    "Effect of the Text-Cleaning Decisions"
)

ax.set_xlabel("Macro-averaged F1 score")
ax.set_ylabel("Cleaning experiment")
ax.legend()
ax.grid(
    axis="x",
    alpha=0.30
)

plt.tight_layout()

plt.savefig(
    "question5_3_cleaning_ablation.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

cleaned_confusion = confusion_matrix(
    test["language"],
    cleaned_nb_predictions,
    labels=language_order
)

cleaned_display = ConfusionMatrixDisplay(
    confusion_matrix=cleaned_confusion,
    display_labels=language_order
)

fig, ax = plt.subplots(
    figsize=(8, 7)
)

cleaned_display.plot(
    ax=ax,
    cmap="Greens",
    colorbar=False,
    values_format="d"
)

ax.set_title(
    "Naive Bayes on Cleaned Text\n"
    f"Accuracy = {cleaned_nb_accuracy:.4f}, "
    f"Macro F1 = {cleaned_nb_macro_f1:.4f}"
)

ax.set_xlabel("Predicted language")
ax.set_ylabel("True language")

plt.tight_layout()

plt.savefig(
    "question5_3_cleaned_nb_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

assert len(train_clean) == len(train)
assert len(test_clean) == len(test)
assert len(cleaned_nb_predictions) == len(test)

print(
    "\ncleaning checks passed."
)

char_model = make_pipeline(
    TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(1, 4),
        sublinear_tf=True
    ),
    LogisticRegression(
        max_iter=2000,
        C=10
    )
)

char_model.fit(
    train_clean,
    train["language"]
)

char_predictions = char_model.predict(
    test_clean
)

char_accuracy = accuracy_score(
    test["language"],
    char_predictions
)

char_macro_f1 = f1_score(
    test["language"],
    char_predictions,
    average="macro"
)

print(
    "Character n-gram test accuracy:",
    f"{char_accuracy:.4f}"
)

print(
    "Character n-gram macro F1:",
    f"{char_macro_f1:.4f}"
)

char_confusion = confusion_matrix(
    test["language"],
    char_predictions,
    labels=language_order
)

char_confusion_table = pd.DataFrame(
    char_confusion,
    index=[
        f"Actual {language}"
        for language in language_order
    ],
    columns=[
        f"Predicted {language}"
        for language in language_order
    ]
)

print("\nCharacter n-gram confusion matrix:")
display(char_confusion_table)

char_display = ConfusionMatrixDisplay(
    confusion_matrix=char_confusion,
    display_labels=language_order
)

fig, ax = plt.subplots(
    figsize=(8, 7)
)

char_display.plot(
    ax=ax,
    cmap="Purples",
    colorbar=False,
    values_format="d"
)

ax.set_title(
    "Character N-gram Language Classifier\n"
    f"Accuracy = {char_accuracy:.4f}, "
    f"Macro F1 = {char_macro_f1:.4f}"
)

ax.set_xlabel("Predicted language")
ax.set_ylabel("True language")

plt.tight_layout()

plt.savefig(
    "question5_4_character_model_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

comparison = pd.DataFrame({
    "Model": [
        "Raw-text word-count Naive Bayes",
        "Cleaned-text word-count Naive Bayes",
        "Cleaned-text character n-gram logistic regression"
    ],
    "Accuracy": [
        baseline_accuracy,
        cleaned_nb_accuracy,
        char_accuracy
    ],
    "Macro F1": [
        baseline_macro_f1,
        cleaned_nb_macro_f1,
        char_macro_f1
    ]
})

comparison["Accuracy improvement"] = (
    comparison["Accuracy"]
    - baseline_accuracy
)

comparison["Macro F1 improvement"] = (
    comparison["Macro F1"]
    - baseline_macro_f1
)

print("\nComparison of the three language models:")

display(
    comparison.style.format({
        "Accuracy": "{:.4f}",
        "Macro F1": "{:.4f}",
        "Accuracy improvement": "{:+.4f}",
        "Macro F1 improvement": "{:+.4f}"
    })
)

x_positions = np.arange(
    len(comparison)
)

bar_width = 0.36

fig, ax = plt.subplots(
    figsize=(12, 6)
)

ax.bar(
    x_positions - bar_width / 2,
    comparison["Accuracy"],
    width=bar_width,
    label="Accuracy"
)

ax.bar(
    x_positions + bar_width / 2,
    comparison["Macro F1"],
    width=bar_width,
    label="Macro F1"
)

ax.set_title(
    "Comparison of the Language-Identification Models"
)

ax.set_xlabel("Model")
ax.set_ylabel("Score")
ax.set_ylim(0, 1)

ax.set_xticks(x_positions)

ax.set_xticklabels(
    [
        "Raw NB",
        "Cleaned NB",
        "Character n-gram"
    ]
)

ax.legend()
ax.grid(
    axis="y",
    alpha=0.30
)

for container in ax.containers:
    ax.bar_label(
        container,
        fmt="%.4f",
        padding=3
    )

plt.tight_layout()

plt.savefig(
    "question5_4_model_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

best_model_row = comparison.loc[
    comparison["Macro F1"].idxmax()
]

print(
    "\nBest-performing model:",
    best_model_row["Model"]
)

print(
    "Best macro F1:",
    f"{best_model_row['Macro F1']:.4f}"
)

assert len(char_predictions) == len(test)
assert char_confusion.sum() == len(test)

print(
    "\nmodel checks passed."
)

from transformers import pipeline

pipeline_device = (
    0
    if torch.cuda.is_available()
    else -1
)

detector = pipeline(
    task="text-classification",
    model="papluca/xlm-roberta-base-language-detection",
    device=pipeline_device
)

print(
    "Pretrained detector loaded successfully."
)

print(
    "Pipeline device:",
    "GPU" if pipeline_device == 0 else "CPU"
)

pretrained_test_messages = (
    test_clean
    .fillna("")
    .astype(str)
    .tolist()
)

pretrained_raw_results = detector(
    pretrained_test_messages,
    batch_size=64,
    truncation=True
)

print("\nFirst five raw pretrained predictions:")

display(
    pd.DataFrame(
        pretrained_raw_results[:5]
    )
)

# The pretrained model uses two-letter language labels

pretrained_label_mapping = {
    "en": "eng",
    "fr": "fra",
    "sw": "swa"
}

# Kinyarwanda and Luganda are not output classes in this pretrained model
# Any unsupported or unrelated prediction is therefore recorded as other

pretrained_predictions = []

pretrained_confidences = []

pretrained_original_labels = []

for result in pretrained_raw_results:

    original_label = (
        result["label"]
        .lower()
        .strip()
    )

    mapped_label = pretrained_label_mapping.get(
        original_label,
        "other"
    )

    pretrained_original_labels.append(
        original_label
    )

    pretrained_predictions.append(
        mapped_label
    )

    pretrained_confidences.append(
        result["score"]
    )

pretrained_predictions = np.array(
    pretrained_predictions
)

pretrained_accuracy = accuracy_score(
    test["language"],
    pretrained_predictions
)

print(
    "\nPretrained-model test accuracy:",
    f"{pretrained_accuracy:.4f}"
)

pretrained_recall_values = recall_score(
    test["language"],
    pretrained_predictions,
    labels=language_order,
    average=None,
    zero_division=0
)

pretrained_recall_table = pd.DataFrame({
    "Language": language_order,
    "Recall": pretrained_recall_values
})

print("\nRecall for each language:")

display(
    pretrained_recall_table.style.format({
        "Recall": "{:.4f}"
    })
)

pretrained_results = pd.DataFrame({
    "id": test["id"],
    "text": test["text"],
    "cleaned_text": test_clean,
    "true_language": test["language"],
    "pretrained_label": pretrained_original_labels,
    "mapped_prediction": pretrained_predictions,
    "confidence": pretrained_confidences
})

print("\nFirst ten detailed pretrained results:")

display(
    pretrained_results.head(10)
)

pretrained_label_counts = (
    pretrained_results["pretrained_label"]
    .value_counts()
    .rename_axis("Pretrained label")
    .reset_index(name="Number of predictions")
)

print(
    "\nLabels produced by the pretrained detector:"
)

display(pretrained_label_counts)

pretrained_confusion_table = pd.crosstab(
    pretrained_results["true_language"],
    pretrained_results["mapped_prediction"]
)

pretrained_confusion_table = (
    pretrained_confusion_table
    .reindex(
        index=language_order,
        columns=language_order + ["other"],
        fill_value=0
    )
)

print(
    "\nPretrained-model confusion table:"
)

display(pretrained_confusion_table)

fig, ax = plt.subplots(
    figsize=(9, 5)
)

bars = ax.bar(
    pretrained_recall_table["Language"],
    pretrained_recall_table["Recall"],
    color="darkorange"
)

ax.set_title(
    "Recall of the Pretrained Language Detector"
)

ax.set_xlabel("Language code")
ax.set_ylabel("Recall")
ax.set_ylim(0, 1)
ax.grid(
    axis="y",
    alpha=0.30
)

ax.bar_label(
    bars,
    fmt="%.4f",
    padding=3
)

plt.tight_layout()

plt.savefig(
    "question5_5_pretrained_recall.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

pretrained_comparison_row = pd.DataFrame({
    "Model": [
        "Pretrained XLM-R language detector"
    ],
    "Accuracy": [
        pretrained_accuracy
    ],
    "Macro F1": [
        f1_score(
            test["language"],
            pretrained_predictions,
            labels=language_order,
            average="macro",
            zero_division=0
        )
    ]
})

extended_comparison = pd.concat(
    [
        comparison[
            [
                "Model",
                "Accuracy",
                "Macro F1"
            ]
        ],
        pretrained_comparison_row
    ],
    ignore_index=True
)

print("\nComparison including the pretrained model:")

display(
    extended_comparison.style.format({
        "Accuracy": "{:.4f}",
        "Macro F1": "{:.4f}"
    })
)

assert (
    len(pretrained_predictions)
    == len(test)
)

assert (
    len(pretrained_raw_results)
    == len(test)
)

print(
    "\npretrained-model checks passed."
)
