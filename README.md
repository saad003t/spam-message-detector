# Spam Message Detector using Naive Bayes

An SMS classifier that labels a message as **spam** or **ham** (not spam), built with scikit-learn. It uses word and character TF-IDF features with Multinomial Naive Bayes.

## Contents

- [Highlights](#highlights)
- [Dataset](#dataset)
- [Method](#method)
- [Results](#results)
- [Error analysis](#error-analysis)
- [Project structure](#project-structure)
- [How to run](#how-to-run)
- [Using the saved model](#using-the-saved-model)
- [Limitations](#limitations)
- [Future work](#future-work)

## Highlights

- Test F1 of **96.53%**, with **97.66% precision** and **95.42% recall**
- Feature extraction inside a pipeline, so cross-validation does not leak vocabulary
- Decision threshold chosen from training data only
- Baseline comparison and error analysis included

## Dataset

The [SMS Spam Collection](https://doi.org/10.24432/C5CC84) from the UCI Machine Learning Repository.

| | Count |
|---|---|
| Original messages | 5,572 |
| Duplicates removed | 403 |
| Messages used | 5,169 |

The classes are imbalanced: about **87.4% ham** and **12.6% spam**. For this reason, precision, recall and F1 matter more than accuracy.

## Method

1. **Cleaning:** lowercase the text and remove everything except English letters, digits and whitespace.
2. **Split:** 80% training (4,135) and 20% test (1,034), stratified by class, with `random_state=42`.
3. **Features:** two TF-IDF vectorizers combined:
   - word unigrams and bigrams
   - character 2–5 grams (within word boundaries, `min_df=2`)
4. **Model:** Multinomial Naive Bayes.
5. **Tuning:** 5-fold stratified cross-validation over `alpha` values from 0.01 to 1.0. Best value: **0.05**.
6. **Threshold:** selected from out-of-fold training predictions, maximizing F1 while keeping precision at least 95%. Chosen value: **0.604**.

## Results

### Test set

| Metric | Score |
|---|---|
| Accuracy | 99.13% |
| Precision (spam) | 97.66% |
| Recall (spam) | 95.42% |
| F1 (spam) | 96.53% |
| ROC-AUC | 0.9961 |
| PR-AUC | 0.9843 |

| | Predicted ham | Predicted spam |
|---|---|---|
| **Actual ham** | 900 | 3 |
| **Actual spam** | 6 | 125 |

![Confusion matrix, ROC curve and precision-recall curve](assets/model_evaluation.png)

### Baseline comparison (5-fold cross-validation on training data)

| Model | Precision | Recall | F1 |
|---|---|---|---|
| Word counts + Naive Bayes | 96.72% | 90.42% | 93.45% |
| Word + character TF-IDF + Naive Bayes | 97.04% | 93.10% | 95.02% |

The richer features mainly improve recall.

## Error analysis

- **False positives (3):** short or informal messages, and one event announcement containing prices.
- **False negatives (6):** mostly promotional or adult-service messages, several written like ordinary sentences.

These observations come from only nine errors, so they are not firm patterns.

## Project structure

```text
spam-message-detector/
├── assets/
│   └── model_evaluation.png
├── data/
│   └── spam.csv
├── notebooks/
│   └── SpamDetectorWithNB.ipynb
├── src/
│   ├── __init__.py
│   └── preprocessing.py
├── .gitignore
├── requirements.txt
└── README.md
```

## How to run

### Local

```bash
git clone https://github.com/saad003t/spam-message-detector.git
cd spam-message-detector
pip install -r requirements.txt notebook
jupyter notebook notebooks/SpamDetectorWithNB.ipynb
```

### Google Colab

Open the notebook from GitHub, add this cell at the top, then run all cells:

```python
!git clone https://github.com/saad003t/spam-message-detector.git
%cd spam-message-detector
```

## Using the saved model

Running the notebook creates `models/spam_detector.joblib`. Run this from the project folder:

```python
import joblib

bundle = joblib.load("models/spam_detector.joblib")
message = ["Congratulations! You've been selected for a free iPhone."]

score = bundle["model"].predict_proba(message)[0, 1]
print("SPAM" if score >= bundle["threshold"] else "HAM")
```

Only load `joblib` files that you trust.

## Limitations

- Trained on English SMS data and not validated for Bangla or Banglish.
- Text in Bangla script is removed during cleaning.
- Currency symbols and punctuation are removed, which may discard useful spam signals.
- The data is old, so modern spam may differ.
- Naive Bayes scores should not be read as reliable probabilities.
- The model was revised after earlier test runs, so the test score may be slightly optimistic.

## Future work

- Keep URLs and currency amounts as special tokens, and compare by cross-validation.
- Collect and label Bangla and Banglish messages.
- Evaluate on newer spam data.
- Build a small web demo.

## Author

**Khan Mohammad Saad**, CSE undergraduate. GitHub: [@saad003t](https://github.com/saad003t)

## Citation

Almeida, T. & Hidalgo, J. (2011). *SMS Spam Collection*. UCI Machine Learning Repository. https://doi.org/10.24432/C5CC84 (CC BY 4.0)
