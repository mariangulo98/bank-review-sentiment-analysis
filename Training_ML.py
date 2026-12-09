import pandas as pd
import numpy as np
import joblib
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

DATA_PATH = r"C:\Users\maria\Desktop\PIA\Proyecto final"


df = pd.read_csv(
    fr"{DATA_PATH}\processed_bank_reviews.csv"
)

X = df["text_ml"] #features, las resenas

y = df["sentiment"] #variable objetivo, el sentimiento

# KFOLD para modelos ML: Naive Bayes y SVM

skf = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# NB: Experimentos con diferentes configuraciones de vectorización y parámetros del modelo
nb_experiments = [

    {
        "name": "NB_E1",
        "vectorizer": {
            "ngram_range": (1,3),
            "max_features": 15000,
            "min_df": 2,
            "max_df": 0.95,
            "sublinear_tf": True
        },
        "model": MultinomialNB(
            alpha=0.01
        )
    },

    {
        "name": "NB_E2",
        "vectorizer": {
            "ngram_range": (1,2),
            "max_features": 10000
        },
        "model": MultinomialNB(
            alpha=1.0
        )
    },

    {
        "name": "NB_E3",
        "vectorizer": {
            "ngram_range": (1,2),
            "max_features": 10000,
            "sublinear_tf": True
        },
        "model": MultinomialNB(
            alpha=0.5
        )
    },

    {
        "name": "NB_E4",
        "vectorizer": {
            "ngram_range": (1,2),
            "max_features": 15000,
            "sublinear_tf": True
        },
        "model": MultinomialNB(
            alpha=0.1
        )
    }

]

# SVM: Experimentos con diferentes configuraciones de vectorización y parámetros del modelo

svm_experiments = [

    {
        "name": "SVM_E1",
        "vectorizer": {
            "ngram_range": (1,3),
            "max_features": 15000,
            "min_df": 2,
            "max_df": 0.95,
            "sublinear_tf": True
        },
        "model": LinearSVC(
            C=5.0,
            class_weight="balanced",
            random_state=42
        )
    },

    {
        "name": "SVM_E2",
        "vectorizer": {
            "ngram_range": (1,2),
            "max_features": 10000,
            "min_df": 2,
            "max_df": 0.95,
            "sublinear_tf": True
        },
        "model": LinearSVC(
            C=0.5,
            class_weight="balanced",
            random_state=42
        )
    },

    {
        "name": "SVM_E3",
        "vectorizer": {
            "ngram_range": (1,2),
            "max_features": 10000,
            "min_df": 2,
            "max_df": 0.95,
            "sublinear_tf": True
        },
        "model": LinearSVC(
            C=1.0,
            class_weight="balanced",
            random_state=42
        )
    },

    {
        "name": "SVM_E4",
        "vectorizer": {
            "ngram_range": (1,2),
            "max_features": 10000,
            "min_df": 2,
            "max_df": 0.95,
            "sublinear_tf": True
        },
        "model": LinearSVC(
            C=5.0,
            class_weight="balanced",
            random_state=42
        )
    }

]


def run_experiments(
    experiments,
    model_name
):

    results = []

    best_f1 = 0

    best_experiment = None

    for exp in experiments:

        print(f"\nEjecutando {exp['name']}")

        fold_accuracy = []
        fold_precision = []
        fold_recall = []
        fold_f1 = []

        for train_idx, val_idx in skf.split(X, y):

            X_train = X.iloc[train_idx]
            X_val = X.iloc[val_idx]

            y_train = y.iloc[train_idx]
            y_val = y.iloc[val_idx]

            vectorizer = TfidfVectorizer(
                **exp["vectorizer"]
            )

            X_train_tfidf = (
                vectorizer.fit_transform(
                    X_train
                )
            )

            X_val_tfidf = (
                vectorizer.transform(
                    X_val
                )
            )

            model = exp["model"]

            model.fit(
                X_train_tfidf,
                y_train
            )

            predictions = model.predict(
                X_val_tfidf
            )

            fold_accuracy.append(
                accuracy_score(
                    y_val,
                    predictions
                )
            )

            fold_precision.append(
                precision_score(
                    y_val,
                    predictions,
                    average="macro",
                    zero_division=0
                )
            )

            fold_recall.append(
                recall_score(
                    y_val,
                    predictions,
                    average="macro",
                    zero_division=0
                )
            )

            fold_f1.append(
                f1_score(
                    y_val,
                    predictions,
                    average="macro",
                    zero_division=0
                )
            )

        result = {

            "experiment": exp["name"],

            "accuracy": np.mean(
                fold_accuracy
            ),

            "precision_macro": np.mean(
                fold_precision
            ),

            "recall_macro": np.mean(
                fold_recall
            ),

            "f1_macro": np.mean(
                fold_f1
            )

        }

        results.append(
            result
        )

        if result["f1_macro"] > best_f1:

            best_f1 = result["f1_macro"]

            best_experiment = exp

    results_df = pd.DataFrame(
        results
    )

    results_df = results_df.sort_values(
        "f1_macro",
        ascending=False
    )

    results_df.to_csv(
        fr"{DATA_PATH}\{model_name.lower()}_results.csv",
        index=False
    )

    print("\nRanking de Experimentos")
    print(results_df)

    print("\nMejor Experimento")
    print(best_experiment["name"])

    return best_experiment, results_df


# Modelo seleccionado NB: mejor experimento según F1-macro

print("\n====================")
print("NAIVE BAYES")
print("====================")

best_nb, nb_results = run_experiments(
    nb_experiments,
    "NB"
)

nb_vectorizer = TfidfVectorizer(
    **best_nb["vectorizer"]
)

X_tfidf = nb_vectorizer.fit_transform(
    X
)

best_nb_model = best_nb["model"]

best_nb_model.fit(
    X_tfidf,
    y
)

joblib.dump(
    best_nb_model,
    fr"{DATA_PATH}\best_nb.pkl"
)

joblib.dump(
    nb_vectorizer,
    fr"{DATA_PATH}\best_nb_vectorizer.pkl"
)

# Modelo seleccionado SVM: mejor experimento según F1-macro

print("\n====================")
print("SVM")
print("====================")

best_svm, svm_results = run_experiments(
    svm_experiments,
    "SVM"
)

svm_vectorizer = TfidfVectorizer(
    **best_svm["vectorizer"]
)

X_tfidf = svm_vectorizer.fit_transform(
    X
)

best_svm_model = best_svm["model"]

best_svm_model.fit(
    X_tfidf,
    y
)

joblib.dump(
    best_svm_model,
    fr"{DATA_PATH}\best_svm.pkl"
)

joblib.dump(
    svm_vectorizer,
    fr"{DATA_PATH}\best_svm_vectorizer.pkl"
)

# Comparativo final
comparison = pd.DataFrame({

    "model": [
        "Naive Bayes",
        "SVM"
    ],

    "best_experiment": [
        best_nb["name"],
        best_svm["name"]
    ],

    "f1_macro": [
        nb_results.iloc[0]["f1_macro"],
        svm_results.iloc[0]["f1_macro"]
    ]

})

comparison.to_csv(
    fr"{DATA_PATH}\ml_model_comparison.csv",
    index=False
)
