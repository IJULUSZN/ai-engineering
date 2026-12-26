# Smile Detection and Language Identification

Train a convolutional model on CelebA smile labels and compare word and character representations for short-text language classification.

## Objective

How much task-specific feature design is needed for two different classification problems? The vision experiment learns visual features with a CNN trained on smile labels. The language experiment benchmarks word-count Naive Bayes against cleaned character n-gram models on short messages.

## Results

The CNN reached 90.00% accuracy and 0.8962 F1 on 2,000 held-out images. Character n-gram logistic regression reached 0.9459 macro F1 on the language test set.



| Task | Model | Evaluation | Result |
| :--- | :--- | :--- | :--- |
| Smile detection | Convolutional classifier | Held-out images | 90.00% accuracy, 0.8962 F1 |
| Language identification | Character TF-IDF and logistic regression | Held-out messages | 94.59% accuracy, 0.9459 macro F1 |

The CNN detected 86.30% of positive smile labels with 93.20% precision. Character features capture recurring language patterns in short messages even when entire words are rare.

## What the results show

The vision model's precision exceeded its recall, so missed smiles were more common than false smile detections on the recorded test split. The language result shows that character patterns are useful when texts are short and full words may appear infrequently.

## Reproduce

Download CelebA through an authorized source and place the attributes CSV and aligned images under `data/celeba` using the layout in the setup cell. Place the original split and text CSVs (`smile_subset.csv`, `lang_train.csv`, `lang_test.csv`) under `data/benchmark`. The pretrained comparison downloads a model from Hugging Face. A GPU speeds up CNN training.

Run from this project directory in a separate Python environment:

```bash
python -m pip install -r requirements.txt
python -m jupyter notebook analysis.ipynb
```

## Limitations

The vision result measures smile-label prediction on CelebA. The language benchmark uses a fixed curated split, and results may shift with message length, dialect, or domain.

## Run from the repository root

```bash
python -m pip install -r vision-and-language-classification/requirements.txt
python vision-and-language-classification/main.py smile
python vision-and-language-classification/main.py language
```
