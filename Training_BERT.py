import os
import torch
import numpy as np
import pandas as pd

from datasets import Dataset

from transformers import (
    DistilBertTokenizerFast,
    DistilBertForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback
)

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix
)

from sklearn.utils.class_weight import compute_class_weight

import seaborn as sns
import matplotlib.pyplot as plt

# Configuracion 
DATA_PATH = "/content/drive/MyDrive/Proyecto FInal PIA"

DEVICE = (
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

train_df = pd.read_csv(
    f"{DATA_PATH}/train_bert.csv"
)

validation_df = pd.read_csv(
    f"{DATA_PATH}/validation_bert.csv"
)

test_df = pd.read_csv(
    f"{DATA_PATH}/test_bert.csv"
)

# Tokenizer para DistilBERT

tokenizer = DistilBertTokenizerFast.from_pretrained(
    "distilbert-base-uncased"
)

def tokenize(batch):

    return tokenizer(
        batch["text"],
        truncation=True,
        padding="max_length",
        max_length=128
    )


train_dataset = Dataset.from_pandas(
    train_df
)

val_dataset = Dataset.from_pandas(
    validation_df
)

test_dataset = Dataset.from_pandas(
    test_df
)

train_dataset = train_dataset.map(
    tokenize,
    batched=True
)

val_dataset = val_dataset.map(
    tokenize,
    batched=True
)

test_dataset = test_dataset.map(
    tokenize,
    batched=True
)

columns = [
    "input_ids",
    "attention_mask",
    "label"
]

train_dataset.set_format(
    type="torch",
    columns=columns
)

val_dataset.set_format(
    type="torch",
    columns=columns
)

test_dataset.set_format(
    type="torch",
    columns=columns
)

classes = np.unique(
    train_df["label"]
)

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=train_df["label"]
)

class_weights = torch.tensor(
    weights,
    dtype=torch.float
).to(DEVICE)

print("\nClass Weights")
print(class_weights)

def compute_metrics(pred):

    labels = pred.label_ids

    predictions = pred.predictions.argmax(-1)

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            labels,
            predictions,
            average="macro",
            zero_division=0
        )
    )

    accuracy = accuracy_score(
        labels,
        predictions
    )

    return {
        "accuracy": accuracy,
        "precision_macro": precision,
        "recall_macro": recall,
        "f1_macro": f1
    }

# balanceo de clases

class WeightedTrainer(Trainer):

    def compute_loss(
        self,
        model,
        inputs,
        return_outputs=False,
        **kwargs
    ):

        labels = inputs.pop("labels")

        outputs = model(
            **inputs
        )

        logits = outputs.logits

        loss_fn = torch.nn.CrossEntropyLoss(
            weight=class_weights
        )

        loss = loss_fn(
            logits,
            labels
        )

        return (
            (loss, outputs)
            if return_outputs
            else loss
        )

# Experimentos para DistilBERT

experiments = [

    {
        "name": "DistilBERT_E1",
        "lr": 5e-5,
        "batch_size": 16,
        "epochs": 3,
        "weight_decay": 0.01
    },

    {
        "name": "DistilBERT_E2",
        "lr": 3e-5,
        "batch_size": 16,
        "epochs": 4,
        "weight_decay": 0.01
    },

    {
        "name": "DistilBERT_E3",
        "lr": 2e-5,
        "batch_size": 16,
        "epochs": 5,
        "weight_decay": 0.01
    },

    {
        "name": "DistilBERT_E4",
        "lr": 2e-5,
        "batch_size": 8,
        "epochs": 5,
        "weight_decay": 0.05
    }

]

results = []

best_f1 = 0

best_experiment = None

for exp in experiments:

    print(f"\nEjecutando {exp['name']}")

    model = DistilBertForSequenceClassification.from_pretrained(
        "distilbert-base-uncased",
        num_labels=2
    )

    args = TrainingArguments(

        output_dir=f"./{exp['name']}",

        learning_rate=exp["lr"],

        per_device_train_batch_size=exp["batch_size"],

        per_device_eval_batch_size=exp["batch_size"],

        num_train_epochs=exp["epochs"],

        weight_decay=exp["weight_decay"],

        eval_strategy="epoch",

        save_strategy="epoch",

        load_best_model_at_end=True,

        metric_for_best_model="f1_macro",

        greater_is_better=True,

        report_to="none"
    )

    trainer = WeightedTrainer(

        model=model,

        args=args,

        train_dataset=train_dataset,

        eval_dataset=val_dataset,

        compute_metrics=compute_metrics,

        callbacks=[
            EarlyStoppingCallback(
                early_stopping_patience=2
            )
        ]
    )

    trainer.train()

    metrics = trainer.evaluate()

    results.append({

        "experiment": exp["name"],

        "accuracy": metrics["eval_accuracy"],

        "precision_macro": metrics["eval_precision_macro"],

        "recall_macro": metrics["eval_recall_macro"],

        "f1_macro": metrics["eval_f1_macro"]

    })

    if metrics["eval_f1_macro"] > best_f1:

        best_f1 = metrics["eval_f1_macro"]

        best_experiment = exp

results_df = pd.DataFrame(
    results
)

results_df = results_df.sort_values(
    "f1_macro",
    ascending=False
)

results_df.to_csv(
    f"{DATA_PATH}/distilbert_results.csv",
    index=False
)

print(results_df)

# Modelo final
print("\nMejor experimento:")
print(best_experiment)

best_model = DistilBertForSequenceClassification.from_pretrained(
    "distilbert-base-uncased",
    num_labels=2
)

final_args = TrainingArguments(

    output_dir=f"./FINAL_{best_experiment['name']}",

    learning_rate=best_experiment["lr"],

    per_device_train_batch_size=best_experiment["batch_size"],

    per_device_eval_batch_size=best_experiment["batch_size"],

    num_train_epochs=best_experiment["epochs"],

    weight_decay=best_experiment["weight_decay"],

    eval_strategy="epoch",

    save_strategy="epoch",

    load_best_model_at_end=True,

    metric_for_best_model="f1_macro",

    greater_is_better=True,

    report_to="none"
)

final_trainer = WeightedTrainer(

    model=best_model,

    args=final_args,

    train_dataset=train_dataset,

    eval_dataset=val_dataset,

    compute_metrics=compute_metrics
)

final_trainer.train()

# Testing del modelo final en el conjunto de prueba

predictions = final_trainer.predict(
    test_dataset
)

y_pred = np.argmax(
    predictions.predictions,
    axis=1
)

y_true = test_df["label"].values

print(
    classification_report(
        y_true,
        y_pred,
        digits=4
    )
)

cm = confusion_matrix(
    y_true,
    y_pred
)

plt.figure(figsize=(6,5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.title(
    f"DistilBERT - {best_experiment['name']}"
)

plt.tight_layout()

plt.savefig(
    f"{DATA_PATH}/distilbert_confusion_matrix.png"
)

plt.close()

# guardar modelo final y tokenizer

final_trainer.save_model(
    f"{DATA_PATH}/best_distilbert_model"
)

tokenizer.save_pretrained(
    f"{DATA_PATH}/best_distilbert_model"
)