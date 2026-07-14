"""
Train ModernBERT-large + LoRA. Library code lives in src/detector/;
this script just wires it together.

Setup:  pip install -e .  &&  pip install -r requirements.txt
Usage:  python train.py [--seeds 42] [--epochs 10] [--smoke-test]
"""
import argparse
import os
import pickle

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix, matthews_corrcoef, precision_recall_fscore_support, roc_auc_score, accuracy_score
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer, EarlyStoppingCallback, TrainingArguments

from detector.data import load_data, tokenize_df
from detector.model import FocalLossTrainer, build_model, ci95, compute_metrics

CONFIG = dict(
    model_id="answerdotai/ModernBERT-large",
    max_length=256,
    lora_r=64, lora_alpha=128, lora_dropout=0.1,
    focal_gamma=2.0,
    batch_size=16, grad_accum_steps=2, learning_rate=1e-4,
    epochs=10, early_stop_patience=5, seeds=[7, 42, 123],
    data_repo="https://github.com/shamylafirdoos/Gpt-vs-Human-Text-Classification.git",
    output_dir="./output",
)


def run_smoke_test():
    tok = AutoTokenizer.from_pretrained(CONFIG["model_id"])
    model = build_model(CONFIG["model_id"], CONFIG["lora_r"], CONFIG["lora_alpha"], CONFIG["lora_dropout"])
    batch = tok(["real text", "generated text"], padding=True, truncation=True, return_tensors="pt")
    logits = model(**batch).logits
    assert logits.shape == (2, 2), f"unexpected logits shape {logits.shape}"
    print("SMOKE TEST PASSED")


def train_one_seed(seed, df, tokenizer, args):
    torch.manual_seed(seed)
    np.random.seed(seed)
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=seed, stratify=df["label"])
    tok_train = tokenize_df(train_df, tokenizer, CONFIG["max_length"])
    tok_test = tokenize_df(test_df, tokenizer, CONFIG["max_length"])

    model = build_model(CONFIG["model_id"], CONFIG["lora_r"], CONFIG["lora_alpha"], CONFIG["lora_dropout"])
    model.to("cuda" if torch.cuda.is_available() else "cpu")

    training_args = TrainingArguments(
        output_dir=f"{args.output_dir}/run_seed{seed}",
        num_train_epochs=args.epochs,
        per_device_train_batch_size=CONFIG["batch_size"],
        per_device_eval_batch_size=CONFIG["batch_size"],
        gradient_accumulation_steps=CONFIG["grad_accum_steps"],
        learning_rate=CONFIG["learning_rate"],
        warmup_ratio=0.06, weight_decay=0.01,
        eval_strategy="epoch", save_strategy="epoch", save_total_limit=1,
        load_best_model_at_end=True, metric_for_best_model="f1", greater_is_better=True,
        fp16=True, gradient_checkpointing=True, report_to="none", seed=seed,
    )
    trainer = FocalLossTrainer(
        model=model, args=training_args, train_dataset=tok_train, eval_dataset=tok_test,
        processing_class=tokenizer, compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=CONFIG["early_stop_patience"])],
        focal_gamma=CONFIG["focal_gamma"],
    )
    trainer.train()

    preds = trainer.predict(tok_test)
    y_pred = np.argmax(preds.predictions, axis=1)
    y_true = list(tok_test["label"])
    probs = torch.softmax(torch.tensor(preds.predictions, dtype=torch.float32), dim=1).numpy()[:, 1]

    result = {
        "seed": seed, "acc": accuracy_score(y_true, y_pred),
        "f1": precision_recall_fscore_support(y_true, y_pred, average="macro")[2],
        "auc": roc_auc_score(y_true, probs), "mcc": matthews_corrcoef(y_true, y_pred),
        "cm": confusion_matrix(y_true, y_pred),
        "report": classification_report(y_true, y_pred, target_names=["Human", "AI"]),
    }
    trainer.save_model(f"{args.output_dir}/best_model_seed{seed}")
    del model, trainer
    torch.cuda.empty_cache()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=CONFIG["seeds"])
    parser.add_argument("--epochs", type=int, default=CONFIG["epochs"])
    parser.add_argument("--output-dir", type=str, default=CONFIG["output_dir"])
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    if args.smoke_test:
        run_smoke_test()
        return

    os.makedirs(args.output_dir, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(CONFIG["model_id"])
    df = load_data(CONFIG["data_repo"])
    print(f"Dataset: {len(df)} rows\n{df['label'].value_counts()}")

    results = [train_one_seed(s, df, tokenizer, args) for s in args.seeds]
    with open(f"{args.output_dir}/seed_results.pkl", "wb") as f:
        pickle.dump(results, f)

    mean, half = ci95([r["acc"] for r in results])
    print(f"\nFINAL: accuracy = {mean*100:.2f}% +/- {half*100:.2f}% (95% CI, n={len(results)} seeds)")
    best = results[int(np.argmax([r['acc'] for r in results]))]
    print(f"\nBest seed: {best['seed']}\n{best['report']}")
    print(f"Copy to ./saved_model for app.py:  cp -r {args.output_dir}/best_model_seed{best['seed']} saved_model")


if __name__ == "__main__":
    main()
