from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Tuple

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier


@dataclass
class Metrics:
    accuracy: float
    f1: float
    recall: float


def build_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 4),
        min_df=2,
        max_df=0.95,
    )


def train_svm(texts: Iterable[str], labels: Iterable[int]) -> Pipeline:
    vectorizer = build_vectorizer()
    clf = SVC(
        kernel="linear",
        probability=True,
        class_weight="balanced",
        random_state=7,
    )
    model = Pipeline([("tfidf", vectorizer), ("clf", clf)])
    model.fit(list(texts), list(labels))
    return model


def train_rf(texts: Iterable[str], labels: Iterable[int]) -> Pipeline:
    vectorizer = build_vectorizer()
    clf = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        class_weight="balanced_subsample",
        random_state=7,
        n_jobs=-1,
    )
    model = Pipeline([("tfidf", vectorizer), ("clf", clf)])
    model.fit(list(texts), list(labels))
    return model


def train_models(texts: Iterable[str], labels: Iterable[int]) -> Dict[str, Pipeline]:
    return {
        "svm": train_svm(texts, labels),
        "rf": train_rf(texts, labels),
    }


def evaluate_model(model: Pipeline, texts: Iterable[str], labels: Iterable[int]) -> Metrics:
    preds = model.predict(list(texts))
    y_true = list(labels)
    return Metrics(
        accuracy=accuracy_score(y_true, preds),
        f1=f1_score(y_true, preds, zero_division=0),
        recall=recall_score(y_true, preds, zero_division=0),
    )


def evaluate_models(
    models: Dict[str, Pipeline],
    texts: Iterable[str],
    labels: Iterable[int],
) -> Dict[str, Metrics]:
    return {name: evaluate_model(model, texts, labels) for name, model in models.items()}


def metrics_to_rows(metrics_map: Dict[str, Metrics]) -> Iterable[Tuple[str, float, float, float]]:
    for name, metrics in metrics_map.items():
        yield (name, metrics.accuracy, metrics.f1, metrics.recall)
