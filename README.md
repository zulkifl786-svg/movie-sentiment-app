# Movie Review Sentiment Classification

A scikit-learn pipeline that classifies movie reviews as **Positive**, **Neutral** or **Negative**, with a web app that predicts the sentiment of new reviews.

**Live app:** https://movie-sentiment-app.vercel.app

## Overview

Reviews were collected from the TMDB API and stored in Supabase. TMDB reviews have no sentiment labels, so labels are derived from the reviewer's numeric rating:

| Rating | Label |
|---|---|
| 4 or below | Negative |
| Above 4 and below 7 | Neutral |
| 7 or above | Positive |

Unrated reviews are excluded.

## Dataset

- Source: TMDB reviews stored in a Supabase table
- Size after cleaning: **2,108 reviews**

| Class | Reviews |
|---|---|
| Positive | 1,202 |
| Neutral | 499 |
| Negative | 407 |

Cleaning steps:
- drop rows with a missing rating or review text
- remove empty texts and duplicate reviews
- lowercase, strip HTML and links, normalize whitespace
- join negation words to the next word (`not good` becomes `not_good`) so the model can learn negation

## Method

1. Stratified 80/20 train/test split (1,686 train, 422 test), so class proportions are preserved.
2. Pipeline: `TfidfVectorizer` followed by `LogisticRegression(class_weight="balanced")`. TF-IDF is fitted only on training data inside the pipeline, which prevents information leakage.
3. `GridSearchCV` with 5-fold `StratifiedKFold`, scored by macro F1.
4. Searched parameters: n-gram range, minimum document frequency, stop-word handling and regularization strength `C`.
5. Compared against a majority-class baseline and evaluated once on the held-out test set.

Best parameters: `C=1`, `min_df=2`, `ngram_range=(1, 1)`, `stop_words="english"`.
Best cross-validated macro F1: **0.644**.

## Results (held-out test set, 422 reviews)

| Metric | Majority baseline | Tuned model |
|---|---|---|
| Accuracy | 0.57 | **0.70** |
| Macro precision | 0.19 | **0.65** |
| Macro recall | 0.33 | **0.63** |
| Macro F1 | 0.24 | **0.64** |

Per class (tuned model):

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Negative | 0.62 | 0.59 | 0.61 | 81 |
| Neutral | 0.54 | 0.45 | 0.49 | 100 |
| Positive | 0.78 | 0.85 | 0.81 | 241 |

The baseline always predicts Positive, so its Negative and Neutral scores are zero. The confusion matrix is in `confusion_matrix.png`.

### Example predictions

| Review | Prediction | Negative / Neutral / Positive |
|---|---|---|
| This movie is not good at all. | Negative | 0.53 / 0.26 / 0.22 |
| I did not enjoy it. | Negative | 0.36 / 0.31 / 0.33 |
| It was not bad. | Positive | 0.33 / 0.33 / 0.34 |
| Not great, not terrible. I would not watch it again, but I did not hate it. | Neutral | 0.29 / 0.41 / 0.30 |
| Absolutely brilliant film. The acting was superb. | Positive | 0.43 / 0.13 / 0.44 |
| Terrible movie. The plot made no sense and the acting was awful. | Negative | 0.83 / 0.12 / 0.05 |

## Limitations

- Ratings are only a proxy for sentiment, and labels near the cutoffs (4 vs 5, 6 vs 7) are noisy.
- Neutral and Negative are the weakest classes. Most errors fall into the neighbouring class.
- It is a bag-of-words model, so sarcasm, tone and complex sentence structure are not understood.
- It was trained on long TMDB reviews, so very short inputs often get low-confidence predictions. The app shows a warning when the top probability is below 45%.
- Sarcasm and irony are misclassified, sometimes with high confidence.
- Confidence scores are not a guarantee of correctness. The app only warns when the top probability is below 45%.
- A pretrained transformer model (for example BERT) would be needed to handle sarcasm and subtle context, and is left as future work.

## Known failure cases

The model was also tested on hand-written reviews designed to be difficult. These are the failures found, shown with the model's output.

| Review | Expected | Predicted | Negative / Neutral / Positive |
|---|---|---|---|
| Fantastic, I love paying to be bored. | Negative | Positive | 0.14 / 0.15 / 0.71 |

**Why it fails:** the classifier is a bag-of-words model (TF-IDF with Logistic Regression). It sums the learned weight of each word, so strongly positive words such as "fantastic" and "love" outweigh a single negative word, and it cannot detect sarcasm or irony. The confidence score reflects how strongly the words point to a class, not whether the prediction is correct, so the model can be confidently wrong.

## Project structure

```
api/
  index.py            Flask API (POST /api/predict)
  preprocessor.py     text cleaning shared by training and the app
  model.joblib        trained pipeline
public/
  index.html          web interface
collect_p2.py         collects extra rated reviews from TMDB into Supabase
data.py               loads and cleans the dataset from Supabase
train.py              trains, tunes and evaluates the model
test_model.py         prints predictions for sample reviews
confusion_matrix.png  test-set confusion matrix
requirements.txt
vercel.json
```

## Run locally

Install dependencies:

```
pip install flask scikit-learn joblib pandas matplotlib python-dotenv supabase requests
```

Create `file.env` next to `data.py`:

```
SUPABASE_URL=your-project-url
SUPABASE_KEY=your-supabase-key
TMDB_READ_ACCESS_TOKEN=your-tmdb-token
```

Then run:

```
python collect_p2.py
python data.py
python train.py
python test_model.py
python api/index.py
```

`train.py` saves the trained pipeline to `api/model.joblib`. Never commit `file.env`.

## Deployment

The app is deployed on Vercel from this repository. Vercel serves `public/index.html` and runs `api/index.py` as a Flask function. After retraining, commit the new `api/model.joblib` together with `api/preprocessor.py` to redeploy.

## API

```
POST /api/predict
Content-Type: application/json

{"text": "Great movie, loved every minute."}
```

Response:

```
{"sentiment": "Positive", "probabilities": {"Negative": 0.1, "Neutral": 0.2, "Positive": 0.7}}
```

## Tech stack

Python, scikit-learn, pandas, Flask, Supabase, TMDB API, Vercel.
