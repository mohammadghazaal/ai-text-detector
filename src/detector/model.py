"""Model construction, focal loss, and evaluation metrics."""
import numpy as np
import torch
from peft import LoraConfig, TaskType, get_peft_model
from scipy import stats
from sklearn.metrics import (
    accuracy_score, matthews_corrcoef, precision_recall_fscore_support, roc_auc_score,
)
from torch import nn
from transformers import AutoModelForSequenceClassification, Trainer


def build_model(model_id: str, lora_r: int, lora_alpha: int, lora_dropout: float):
    """ModernBERT-large backbone, frozen, wrapped in a LoRA adapter."""
    base = AutoModelForSequenceClassification.from_pretrained(model_id, num_labels=2, ignore_mismatched_sizes=True)
    base.gradient_checkpointing_enable()
    lora_cfg = LoraConfig(
        task_type=TaskType.SEQ_CLS, r=lora_r, lora_alpha=lora_alpha,
        lora_dropout=lora_dropout, bias="none", target_modules="all-linear",
    )
    return get_peft_model(base, lora_cfg)


class FocalLossTrainer(Trainer):
    """Focal loss: down-weights easy examples, focuses training on hard ones."""

    def __init__(self, *args, focal_gamma: float = 2.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.focal_gamma = focal_gamma

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        logits = model(**inputs).logits
        p_t = torch.softmax(logits, dim=1)[range(len(labels)), labels]
        weight = (1 - p_t) ** self.focal_gamma
        loss = (weight * nn.CrossEntropyLoss(reduction="none")(logits, labels)).mean()
        return (loss, {"logits": logits}) if return_outputs else loss


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average="macro")
    probs = torch.softmax(torch.tensor(logits, dtype=torch.float32), dim=1).numpy()[:, 1]
    return {
        "accuracy": accuracy_score(labels, preds), "f1": f1, "precision": precision,
        "recall": recall, "mcc": matthews_corrcoef(labels, preds), "auc": roc_auc_score(labels, probs),
    }


def ci95(values):
    """95% confidence interval: (mean, half-width)."""
    mean = np.mean(values)
    half = stats.sem(values) * stats.t.ppf(0.975, df=len(values) - 1)
    return mean, half
