import re

NEGATORS = r"(?:not|no|never|cannot|cant|dont|doesnt|didnt|isnt|wasnt|arent|werent|wont|wouldnt|couldnt|shouldnt)"


def clean_text(t):
    t = t.lower()
    t = re.sub(r"<.*?>", " ", t)
    t = re.sub(r"http\S+", " ", t)
    t = t.replace("\u2019", "'").replace("'", "")
    t = re.sub(rf"\b({NEGATORS})\s+(\w+)", r"\1_\2", t)
    t = re.sub(r"\s+", " ", t)
    return t.strip()