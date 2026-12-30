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
- Size after cleaning: **3,621 reviews**

| Class | Reviews |
|---|---|
| Positive | 2,100 |
| Neutral | 881 |
| Negative | 640 |

Cleaning steps:
- drop rows with a missing rating or review text
- remove empty texts and duplicate reviews
- lowercase, strip HTML and links, normalize whitespace
- join negation words to the next word (`not good` becomes `not_good`) so the model can learn negation

## Method

1. Stratified 80/20 train/test split (2,896 train, 725 test), so class proportions are preserved.
2. Pipeline: `TfidfVectorizer` followed by `LogisticRegression(class_weight="balanced")`. TF-IDF is fitted only on training data inside the pipeline, which prevents information leakage.
3. `GridSearchCV` with 5-fold `StratifiedKFold`, scored by macro F1.
4. Searched parameters: n-gram range, minimum document frequency, stop-word handling and regularization strength `C`.
5. Compared against a majority-class baseline and evaluated once on the held-out test set.

Best parameters: `C=10`, `min_df=1`, `ngram_range=(1, 1)`, `stop_words=None`.
Best cross-validated macro F1: **0.653**.

## Results (held-out test set, 725 reviews)

| Metric | Majority baseline | Tuned model |
|---|---|---|
| Accuracy | 0.58 | **0.72** |
| Macro precision | 0.19 | **0.66** |
| Macro recall | 0.33 | **0.65** |
| Macro F1 | 0.24 | **0.66** |

Per class (tuned model):

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Negative | 0.65 | 0.59 | 0.61 | 128 |
| Neutral | 0.55 | 0.51 | 0.53 | 176 |
| Positive | 0.80 | 0.85 | 0.82 | 421 |

The baseline always predicts Positive, so its Negative and Neutral scores are zero. The confusion matrix is in `confusion_matrix.png`.

### Example predictions

Output of `test_model.py` for hand-written reviews:

| Review | Prediction | Negative / Neutral / Positive |
|---|---|---|
| This movie is not good at all. | | |
| I did not enjoy it. | | |
| It was not bad. | | |
| Not great, not terrible. I would not watch it again, but I did not hate it. | | |
| Absolutely brilliant film. The acting was superb. | | |
| Terrible movie. The plot made no sense and the acting was awful. | | |

## Known failure cases

The model was also tested on hand-written reviews designed to be difficult.

| Review | Expected | Predicted | Negative / Neutral / Positive |
|---|---|---|---|
| Fantastic, I love paying to be bored. | Negative | | |

**Why it fails:** the classifier is a bag-of-words model (TF-IDF with Logistic Regression). It sums the learned weight of each word, so strongly positive words such as "fantastic" and "love" can outweigh a single negative word, and it cannot detect sarcasm or irony. The confidence score reflects how strongly the words point to a class, not whether the prediction is correct, so the model can be confidently wrong.

## Limitations

- Ratings are only a proxy for sentiment, and labels near the cutoffs (4 vs 5, 6 vs 7) are noisy.
- Neutral and Negative are the weakest classes. Most errors fall into the neighbouring class.
- It is a bag-of-words model, so sarcasm, irony and complex sentence structure are not understood.
- Confidence scores are not a guarantee of correctness. The app only warns when the top probability is below 45%.
- It was trained on long TMDB reviews, so very short inputs often get low-confidence predictions.
- A pretrained transformer model (for example BERT) would be needed to handle sarcasm and subtle context, and is left as future work.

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
