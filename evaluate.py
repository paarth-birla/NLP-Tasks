"""
evaluate.py
Evaluation script: loads a trained model checkpoint and computes test metrics.

Usage:
  python evaluate.py --model transformer --task sentiment
  python evaluate.py --model all --task all
"""

import argparse
import json
import os
import torch

from utils.data_loader import load_task_data, get_ner_labels
from utils.preprocessing import (
    build_vocabs_for_task, get_dataloaders,
    PAD_IDX, SOS_IDX, EOS_IDX,
)
from utils.metrics import evaluate_predictions
from models.transformer_model import build_transformer
from models.seq2seq_model import build_seq2seq
from models.lstm_model import build_lstm
from models.gru_model import build_gru

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_BUILDERS = {
    "transformer": build_transformer,
    "seq2seq":     build_seq2seq,
    "lstm":        build_lstm,
    "gru":         build_gru,
}
ALL_TASKS  = ["machine_translation", "summarization", "sentiment", "ner"]
ALL_MODELS = ["transformer", "seq2seq", "lstm", "gru"]
NER_LABELS = get_ner_labels()
NUM_NER_CLASSES = len(NER_LABELS)


@torch.no_grad()
def evaluate_model(model_name, task_name, subset=500, batch_size=32, results_dir="results"):
    """Load checkpoint and evaluate on test split."""
    ckpt_path = os.path.join(results_dir, model_name, task_name, "best_model.pt")
    if not os.path.exists(ckpt_path):
        print(f"  [SKIP] No checkpoint found: {ckpt_path}")
        return None

    data   = load_task_data(task_name, subset_size=subset)
    vocabs = build_vocabs_for_task(task_name, data)
    loaders = get_dataloaders(task_name, data, vocabs, batch_size=batch_size)

    num_classes = 2 if task_name == "sentiment" else NUM_NER_CLASSES
    build_fn = MODEL_BUILDERS[model_name]

    if task_name in ("machine_translation", "summarization"):
        src_v, tgt_v = vocabs
        model = build_fn(task_name, len(src_v), tgt_vocab_size=len(tgt_v),
                         num_classes=num_classes)
    else:
        model = build_fn(task_name, len(vocabs), num_classes=num_classes)

    model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
    model = model.to(DEVICE)
    model.eval()

    test_loader = loaders.get("test")
    if test_loader is None:
        print(f"  [SKIP] No test data for {task_name}")
        return None

    all_preds, all_refs = [], []

    for batch in test_loader:
        if task_name in ("machine_translation", "summarization"):
            src, tgt, src_len, _ = batch
            src, tgt = src.to(DEVICE), tgt.to(DEVICE)
            gen = model.greedy_decode(src, sos_idx=SOS_IDX, eos_idx=EOS_IDX)
            tgt_v = vocabs[1] if isinstance(vocabs, tuple) else vocabs
            for i in range(gen.size(0)):
                all_preds.append(" ".join(tgt_v.decode(gen[i].tolist())))
                all_refs.append(" ".join(tgt_v.decode(tgt[i].tolist())))
        elif task_name == "sentiment":
            src, labels, _ = batch
            src = src.to(DEVICE)
            outputs = model(src)
            all_preds.extend(outputs.argmax(-1).cpu().tolist())
            all_refs.extend(labels.tolist())
        elif task_name == "ner":
            src, labels, _ = batch
            src, labels = src.to(DEVICE), labels.to(DEVICE)
            outputs = model(src)
            pred_ids = outputs.argmax(-1).cpu().tolist()
            ref_ids  = labels.cpu().tolist()
            for p_seq, r_seq in zip(pred_ids, ref_ids):
                valid_p = [p for p, r in zip(p_seq, r_seq) if r != -1]
                valid_r = [r for r in r_seq if r != -1]
                all_preds.append(valid_p)
                all_refs.append(valid_r)

    metrics = evaluate_predictions(task_name, all_preds, all_refs,
                                    label_names=NER_LABELS if task_name == "ner" else None)
    metrics = {k: round(v, 4) for k, v in metrics.items() if isinstance(v, float)}
    print(f"  [{model_name}|{task_name}] Test metrics: {metrics}")

    # Update saved results
    save_path = os.path.join(results_dir, model_name, task_name)
    curves_file = os.path.join(save_path, "training_curves.json")
    if os.path.exists(curves_file):
        with open(curves_file) as f:
            history = json.load(f)
        history["test_metrics"] = metrics
        with open(curves_file, "w") as f:
            json.dump(history, f, indent=2)

    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",  default="transformer",
                        choices=ALL_MODELS + ["all"])
    parser.add_argument("--task",   default="sentiment",
                        choices=ALL_TASKS + ["all"])
    parser.add_argument("--subset", type=int, default=500)
    args = parser.parse_args()

    models = ALL_MODELS if args.model == "all" else [args.model]
    tasks  = ALL_TASKS  if args.task  == "all" else [args.task]

    summary = {}
    for m in models:
        summary[m] = {}
        for t in tasks:
            metrics = evaluate_model(m, t, subset=args.subset)
            summary[m][t] = metrics or {}

    print("\n=== Evaluation Summary ===")
    for m, task_dict in summary.items():
        for t, met in task_dict.items():
            print(f"  {m:12s} | {t:25s} | {met}")


if __name__ == "__main__":
    main()
