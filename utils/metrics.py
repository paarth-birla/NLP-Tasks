"""
metrics.py
Unified evaluation metrics: BLEU, ROUGE, Accuracy/F1, Precision/Recall, NER.
"""

import numpy as np
from typing import List, Union

# ── BLEU ──────────────────────────────────────────────────────────────────────
def compute_bleu(predictions: List[str], references: List[str]) -> dict:
    try:
        import sacrebleu
        result = sacrebleu.corpus_bleu(predictions, [references])
        return {
            "bleu": round(result.score, 4),
            "bleu_1": round(result.precisions[0], 4),
            "bleu_2": round(result.precisions[1], 4),
            "bleu_3": round(result.precisions[2], 4),
            "bleu_4": round(result.precisions[3], 4),
            "bp": round(result.bp, 4),
        }
    except Exception as e:
        return {"bleu": 0.0, "error": str(e)}


# ── ROUGE ─────────────────────────────────────────────────────────────────────
def compute_rouge(predictions: List[str], references: List[str]) -> dict:
    try:
        from rouge_score import rouge_scorer
        scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
        r1_list, r2_list, rl_list = [], [], []
        for pred, ref in zip(predictions, references):
            scores = scorer.score(ref, pred)
            r1_list.append(scores["rouge1"].fmeasure)
            r2_list.append(scores["rouge2"].fmeasure)
            rl_list.append(scores["rougeL"].fmeasure)
        return {
            "rouge1": round(float(np.mean(r1_list)), 4),
            "rouge2": round(float(np.mean(r2_list)), 4),
            "rougeL": round(float(np.mean(rl_list)), 4),
        }
    except Exception as e:
        return {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0, "error": str(e)}


# ── Accuracy / F1 ─────────────────────────────────────────────────────────────
def compute_accuracy_f1(predictions: List[int], labels: List[int],
                        average: str = "binary") -> dict:
    try:
        from sklearn.metrics import accuracy_score, f1_score
        acc = accuracy_score(labels, predictions)
        f1 = f1_score(labels, predictions, average=average, zero_division=0)
        return {
            "accuracy": round(float(acc), 4),
            "f1": round(float(f1), 4),
        }
    except Exception as e:
        return {"accuracy": 0.0, "f1": 0.0, "error": str(e)}


# ── Precision / Recall ────────────────────────────────────────────────────────
def compute_precision_recall(predictions: List[int], labels: List[int],
                             average: str = "binary") -> dict:
    try:
        from sklearn.metrics import precision_score, recall_score
        prec = precision_score(labels, predictions, average=average, zero_division=0)
        rec = recall_score(labels, predictions, average=average, zero_division=0)
        return {
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
        }
    except Exception as e:
        return {"precision": 0.0, "recall": 0.0, "error": str(e)}


# ── NER (seqeval) ─────────────────────────────────────────────────────────────
def compute_ner_metrics(predictions: List[List[str]], references: List[List[str]]) -> dict:
    try:
        from seqeval.metrics import classification_report, f1_score, precision_score, recall_score
        f1 = f1_score(references, predictions)
        prec = precision_score(references, predictions)
        rec = recall_score(references, predictions)
        return {
            "f1": round(float(f1), 4),
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
        }
    except Exception as e:
        return {"f1": 0.0, "precision": 0.0, "recall": 0.0, "error": str(e)}


# ── Task-level dispatcher ─────────────────────────────────────────────────────
def evaluate_predictions(task_name: str, predictions, references,
                         label_names=None) -> dict:
    """
    Dispatch evaluation to the right metric function based on task.
    predictions/references formats:
      - machine_translation: List[str]
      - summarization: List[str]
      - sentiment: List[int]
      - ner: List[List[int]] (will be converted to label strings)
    """
    if task_name == "machine_translation":
        return {**compute_bleu(predictions, references),
                **compute_rouge(predictions, references)}

    elif task_name == "summarization":
        return compute_rouge(predictions, references)

    elif task_name == "sentiment":
        avg = "binary" if len(set(references)) <= 2 else "macro"
        return {**compute_accuracy_f1(predictions, references, average=avg),
                **compute_precision_recall(predictions, references, average=avg)}

    elif task_name == "ner":
        if label_names is None:
            label_names = [
                "O", "B-PER", "I-PER", "B-ORG", "I-ORG",
                "B-LOC", "I-LOC", "B-MISC", "I-MISC",
            ]
        # Convert int lists → string label lists
        pred_labels = [[label_names[p] if 0 <= p < len(label_names) else "O"
                       for p in seq] for seq in predictions]
        ref_labels  = [[label_names[r] if 0 <= r < len(label_names) else "O"
                       for r in seq] for seq in references]
        return compute_ner_metrics(pred_labels, ref_labels)

    return {}
