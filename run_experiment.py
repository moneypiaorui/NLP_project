from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.attacks import MLMRewriter, rewrite_texts
from src.data import build_texts, load_dataset, sample_df
from src.models import evaluate_models, metrics_to_rows, train_models


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fraud dialogue experiments")
    parser.add_argument("--train", default="datasets/训练集结果.csv")
    parser.add_argument("--test", default="datasets/测试集结果.csv")
    parser.add_argument("--sample-train", type=int, default=0)
    parser.add_argument("--sample-test", type=int, default=0)
    parser.add_argument("--rewrite", choices=["none", "word", "sentence", "hybrid"], default="hybrid")
    parser.add_argument("--attack-model", choices=["svm", "rf"], default="svm")
    parser.add_argument("--top-n", type=int, default=3)
    parser.add_argument("--min-similarity", type=float, default=0.6)
    parser.add_argument("--rewrite-all", action="store_true", default=False)
    parser.add_argument("--out", default="")
    return parser.parse_args()


def apply_attack(
    df: pd.DataFrame,
    model,
    mode: str,
    top_n: int,
    min_similarity: float,
    only_fraud: bool,
) -> pd.Series:
    mlm = MLMRewriter()
    texts = df["text"].tolist()
    if not only_fraud:
        adv_texts = rewrite_texts(
            model,
            texts,
            mode=mode,
            top_n=top_n,
            min_similarity=min_similarity,
            mlm=mlm,
        )
        return pd.Series(adv_texts)
    adv_texts = []
    for text, label in zip(texts, df["label"].tolist()):
        if label == 1:
            adv_texts.extend(
                rewrite_texts(
                    model,
                    [text],
                    mode=mode,
                    top_n=top_n,
                    min_similarity=min_similarity,
                    mlm=mlm,
                )
            )
        else:
            adv_texts.append(text)
    return pd.Series(adv_texts)


def main() -> None:
    args = parse_args()
    train_df = load_dataset(args.train)
    test_df = load_dataset(args.test)

    train_df = sample_df(train_df, args.sample_train)
    test_df = sample_df(test_df, args.sample_test)

    models = train_models(build_texts(train_df), train_df["label"])

    base_metrics = evaluate_models(models, build_texts(test_df), test_df["label"])
    base_rows = list(metrics_to_rows(base_metrics))
    base_table = pd.DataFrame(base_rows, columns=["model", "accuracy", "f1", "recall"])
    print("Baseline metrics:")
    print(base_table.to_string(index=False))

    if args.rewrite == "none":
        return

    attack_model = models[args.attack_model]
    only_fraud = not args.rewrite_all
    test_df["text_adv"] = apply_attack(
        test_df,
        attack_model,
        args.rewrite,
        args.top_n,
        args.min_similarity,
        only_fraud,
    )
    adv_metrics = evaluate_models(models, test_df["text_adv"], test_df["label"])
    adv_rows = list(metrics_to_rows(adv_metrics))
    adv_table = pd.DataFrame(adv_rows, columns=["model", "accuracy", "f1", "recall"])
    print("\nAdversarial metrics:")
    print(adv_table.to_string(index=False))

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        test_df.to_csv(out_path, index=False, encoding="utf-8")
        print(f"\nSaved adversarial set to: {out_path}")


if __name__ == "__main__":
    main()
