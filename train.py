from pathlib import Path
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

from data import load_dataset

BASE = Path(__file__).parent

df = load_dataset()
print(df["label"].value_counts())

X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["label"], test_size=0.2, stratify=df["label"], random_state=42
)

baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
print("BASELINE")
print(classification_report(y_test, baseline.predict(X_test), zero_division=0))

pipe = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("clf", LogisticRegression(class_weight="balanced", max_iter=1000)),
])

params = {
    "tfidf__ngram_range": [(1, 1), (1, 2)],
    "tfidf__min_df": [1, 2],
    "tfidf__stop_words": [None, "english"],
    "clf__C": [0.1, 1, 10],
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
grid = GridSearchCV(pipe, params, cv=cv, scoring="f1_macro", n_jobs=-1)
grid.fit(X_train, y_train)

print("BEST PARAMS", grid.best_params_)
print("BEST CV F1", round(grid.best_score_, 3))

y_pred = grid.predict(X_test)
print("TUNED MODEL")
print(classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred, labels=grid.classes_)
ConfusionMatrixDisplay(cm, display_labels=grid.classes_).plot(cmap="Blues")
plt.savefig(BASE / "confusion_matrix.png")

joblib.dump(grid.best_estimator_, BASE / "api" / "model.joblib")