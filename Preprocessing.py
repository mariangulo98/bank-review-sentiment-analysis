import re
import contractions
import pandas as pd
import nltk
import numpy as np
import spacy

from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

nltk.download("stopwords", quiet=True)

nlp = spacy.load("en_core_web_sm")

DATA_PATH = r"C:\Users\maria\Desktop\PIA\Proyecto final\bank_reviews3.csv"
OUTPUT_PATH = r"C:\Users\maria\Desktop\PIA\Proyecto final"

# Se conservan negaciones porque modifican directamente la polaridad del sentimiento.
stop_words = set(stopwords.words("english"))
stop_words -= {"no", "not", "never", "nor"}

# Convertir ratings a clasificación binaria
# 0 = Negativo
# 1 = Positivo
#
# Ratings 1 y 2 -> Negativo
# Ratings 3, 4 y 5 -> Positivo

def sentiment_label(rating):

    if rating <= 2:
        return 0

    return 1


def basic_clean(text):

    text = contractions.fix(str(text))
    text = text.lower()

    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)

    text = re.sub(
        r"[^a-zA-Z\s]",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    return text


# Preprocesamiento para ML: reducir dimensionalidad y ruido antes de TF-IDF
def preprocess_ml(text):

    text = basic_clean(text)

    doc = nlp(text)

    tokens = [
        token.lemma_
        for token in doc
        if token.lemma_ not in stop_words
        and len(token.lemma_) > 2
    ]

    return " ".join(tokens)


# Preprocesamiento para DistilBERT: conservar mayor contexto
def preprocess_bert(text):

    return basic_clean(text)


df = pd.read_csv(DATA_PATH)

df = df.drop_duplicates()

df["full_review"] = (
    df["review_title_by_user"].fillna("")
    + " "
    + df["review"].fillna("")
)

df["sentiment"] = df["rating"].apply(
    sentiment_label
)

# Eliminación de reseñas extremadamente cortas.
df = df[
    df["full_review"]
    .str.split()
    .str.len() >= 5
]

df["text_ml"] = (
    df["full_review"]
    .apply(preprocess_ml)
)

df["text_bert"] = (
    df["full_review"]
    .apply(preprocess_bert)
)

processed_df = df[
    [
        "bank",
        "date",
        "address",
        "rating",
        "sentiment",
        "full_review",
        "text_ml",
        "text_bert"
    ]
]

# Pesos por clases

classes = np.unique(
    processed_df["sentiment"]
)

class_weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=processed_df["sentiment"]
)

weights_df = pd.DataFrame(
    {
        "class": classes,
        "weight": class_weights
    }
)

weights_df.to_csv(
    fr"{OUTPUT_PATH}\class_weights.csv",
    index=False
)

#  Datasets para SVM y NB

processed_df.to_csv(
    fr"{OUTPUT_PATH}\processed_bank_reviews.csv",
    index=False
)


# Datasets para DISTILBERT usando train/validation/test

train_bert = train_df[
    ["text_bert", "sentiment"]
].rename(
    columns={
        "text_bert": "text",
        "sentiment": "label"
    }
)

validation_bert = validation_df[
    ["text_bert", "sentiment"]
].rename(
    columns={
        "text_bert": "text",
        "sentiment": "label"
    }
)

test_bert = test_df[
    ["text_bert", "sentiment"]
].rename(
    columns={
        "text_bert": "text",
        "sentiment": "label"
    }
)

train_bert.to_csv(
    fr"{OUTPUT_PATH}\train_bert.csv",
    index=False
)

validation_bert.to_csv(
    fr"{OUTPUT_PATH}\validation_bert.csv",
    index=False
)

test_bert.to_csv(
    fr"{OUTPUT_PATH}\test_bert.csv",
    index=False
)

# Resumen
print("\nDistribución de clases:")
print(
    processed_df["sentiment"]
    .value_counts()
    .sort_index()
)

print("\nPesos de clase:")
print(weights_df)

print("\nDistribución Train DistilBERT:")
print(
    train_df["sentiment"]
    .value_counts()
    .sort_index()
)

print("\nDistribución Validation DistilBERT:")
print(
    validation_df["sentiment"]
    .value_counts()
    .sort_index()
)

print("\nDistribución Test DistilBERT:")
print(
    test_df["sentiment"]
    .value_counts()
    .sort_index()
)
