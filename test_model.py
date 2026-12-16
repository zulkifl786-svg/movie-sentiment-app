import joblib
from api.preprocessor import clean_text

model = joblib.load("api/model.joblib")

tests = [
    "This movie is not good at all.",
    "I did not enjoy it.",
    "It was not bad.",
    "Not great, not terrible. I would not watch it again, but I did not hate it.",
    "Absolutely brilliant film. The acting was superb.",
    "Terrible movie. The plot made no sense and the acting was awful.",
]

for t in tests:
    c = clean_text(t)
    probs = dict(zip(model.classes_, model.predict_proba([c])[0].round(2)))
    print(model.predict([c])[0], probs, "|", t)