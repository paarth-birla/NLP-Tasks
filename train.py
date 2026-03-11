"""
train.py
Unified training script for all models and tasks.

Usage:
  python train.py --model transformer --task sentiment --epochs 5 --subset 500
  python train.py --model lstm --task machine_translation --epochs 10 --subset 2000
  python train.py --model all --task all --epochs 5 --subset 300 --debug
  python train.py --model all --task all --force   # retrain even if weights exist

By default, if a checkpoint (best_model.pt) already exists for a model+task
combination, training is SKIPPED. Pass --force to overwrite existing weights.
"""

import argparse
import json
import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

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

ALL_TASKS   = ["machine_translation", "summarization", "sentiment", "ner"]
ALL_MODELS  = ["transformer", "seq2seq", "lstm", "gru"]

NER_LABELS = get_ner_labels()
NUM_NER_CLASSES = len(NER_LABELS)


# ─── Loss helpers ─────────────────────────────────────────────────────────────
def get_criterion(task):
    if task in ("machine_translation", "summarization"):
        return nn.CrossEntropyLoss(ignore_index=PAD_IDX)
    elif task == "sentiment":
        return nn.CrossEntropyLoss()
    elif task == "ner":
        return nn.CrossEntropyLoss(ignore_index=-1)


def compute_loss(task, outputs, targets):
    crit = get_criterion(task)
    if task in ("machine_translation", "summarization"):
        # outputs: (batch, tgt_len, vocab)  targets: (batch, tgt_len)
        out = outputs[:, 1:, :].contiguous()
        tgt = targets[:, 1:].contiguous()
        return crit(out.view(-1, out.size(-1)), tgt.view(-1))
    elif task == "sentiment":
        return crit(outputs, targets)
    elif task == "ner":
        # outputs: (batch, seq, num_classes)  targets: (batch, seq)
        return crit(outputs.view(-1, outputs.size(-1)), targets.view(-1))


# ─── Train one epoch ──────────────────────────────────────────────────────────
def train_epoch(model, loader, optimizer, task, clip=1.0):
    model.train()
    total_loss = 0.0
    n_batches = 0

    if loader is None:
        return 0.0

    for batch in loader:
        optimizer.zero_grad()

        if task in ("machine_translation", "summarization"):
            src, tgt, src_len, _ = batch
            src, tgt = src.to(DEVICE), tgt.to(DEVICE)
            outputs = model(src, tgt)
        elif task == "sentiment":
            src, labels, src_len = batch
            src, labels = src.to(DEVICE), labels.to(DEVICE)
            outputs = model(src)
            tgt = labels
        elif task == "ner":
            src, labels, src_len = batch
            src, labels = src.to(DEVICE), labels.to(DEVICE)
            outputs = model(src)
            tgt = labels

        loss = compute_loss(task, outputs, tgt)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / max(n_batches, 1)


# ─── Evaluate one epoch ───────────────────────────────────────────────────────
@torch.no_grad()
def evaluate_epoch(model, loader, task, vocabs=None):
    model.eval()
    total_loss = 0.0
    n_batches  = 0
    all_preds, all_refs = [], []

    if loader is None:
        return 0.0, {}

    for batch in loader:
        if task in ("machine_translation", "summarization"):
            src, tgt, src_len, _ = batch
            src, tgt = src.to(DEVICE), tgt.to(DEVICE)
            outputs = model(src, tgt)
            loss = compute_loss(task, outputs, tgt)
            total_loss += loss.item()
            n_batches  += 1

            # Greedy decode for metric computation (limited to avoid OOM)
            if len(all_preds) < 100:
                gen = model.greedy_decode(src[:4], sos_idx=SOS_IDX, eos_idx=EOS_IDX)
                tgt_v = vocabs[1] if isinstance(vocabs, tuple) else vocabs
                src_v = vocabs[0] if isinstance(vocabs, tuple) else vocabs
                for i in range(min(4, gen.size(0))):
                    pred_tokens = tgt_v.decode(gen[i].tolist())
                    ref_tokens  = tgt_v.decode(tgt[i].tolist())
                    all_preds.append(" ".join(pred_tokens))
                    all_refs.append(" ".join(ref_tokens))

        elif task == "sentiment":
            src, labels, _ = batch
            src, labels = src.to(DEVICE), labels.to(DEVICE)
            outputs = model(src)
            loss = compute_loss(task, outputs, labels)
            total_loss += loss.item(); n_batches += 1
            all_preds.extend(outputs.argmax(-1).cpu().tolist())
            all_refs.extend(labels.cpu().tolist())

        elif task == "ner":
            src, labels, _ = batch
            src, labels = src.to(DEVICE), labels.to(DEVICE)
            outputs = model(src)
            loss = compute_loss(task, outputs, labels)
            total_loss += loss.item(); n_batches += 1
            pred_ids = outputs.argmax(-1).cpu().tolist()
            ref_ids  = labels.cpu().tolist()
            for p_seq, r_seq in zip(pred_ids, ref_ids):
                valid_p = [p for p, r in zip(p_seq, r_seq) if r != -1]
                valid_r = [r for r in r_seq if r != -1]
                all_preds.append(valid_p)
                all_refs.append(valid_r)

    avg_loss = total_loss / max(n_batches, 1)
    metrics  = evaluate_predictions(task, all_preds, all_refs,
                                    label_names=NER_LABELS if task == "ner" else None)
    return avg_loss, metrics


# ─── Main training function ───────────────────────────────────────────────────
def train_model(model_name, task_name, epochs=10, subset=None,
                batch_size=32, lr=1e-3, save_dir="results", force=False):
    save_path = os.path.join(save_dir, model_name, task_name)
    ckpt_file  = os.path.join(save_path, "best_model.pt")
    curves_file = os.path.join(save_path, "training_curves.json")

    # ── Skip if already trained ──────────────────────────────────────────────
    if not force and os.path.exists(ckpt_file):
        print(f"\n[SKIP] {model_name.upper()} | {task_name} — checkpoint already exists.")
        print(f"       Use --force to retrain. Checkpoint: {ckpt_file}")
        if os.path.exists(curves_file):
            with open(curves_file) as f:
                return json.load(f)
        return {}

    print(f"\n{'='*60}")
    print(f"  Training: {model_name.upper()} | Task: {task_name}")
    print(f"  Device: {DEVICE}  |  Epochs: {epochs}  |  Subset: {subset}")
    print(f"{'='*60}\n")

    # ── Data ──
    data  = load_task_data(task_name, subset_size=subset)
    vocabs = build_vocabs_for_task(task_name, data)
    loaders = get_dataloaders(task_name, data, vocabs, batch_size=batch_size)

    # ── Build model ──
    build_fn = MODEL_BUILDERS[model_name]
    num_classes = 2 if task_name == "sentiment" else NUM_NER_CLASSES

    if task_name in ("machine_translation", "summarization"):
        src_v, tgt_v = vocabs
        model = build_fn(task_name, len(src_v), tgt_vocab_size=len(tgt_v),
                         num_classes=num_classes)
    else:
        model = build_fn(task_name, len(vocabs), num_classes=num_classes)

    model = model.to(DEVICE)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Model parameters: {total_params:,}")

    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=2, factor=0.5)

    # ── Training loop ──
    history = {"train_loss": [], "val_loss": [], "val_metrics": [], "test_metrics": {}}
    best_val_loss = float("inf")
    os.makedirs(save_path, exist_ok=True)

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_loss = train_epoch(model, loaders.get("train"), optimizer, task_name)
        val_loss, val_metrics = evaluate_epoch(
            model, loaders.get("validation"), task_name, vocabs
        )
        scheduler.step(val_loss)
        elapsed = time.time() - t0

        history["train_loss"].append(round(train_loss, 4))
        history["val_loss"].append(round(val_loss, 4))
        history["val_metrics"].append({k: round(v, 4) for k, v in val_metrics.items()
                                        if isinstance(v, float)})

        metric_str = " | ".join(f"{k}={v:.4f}" for k, v in val_metrics.items()
                                   if isinstance(v, float))
        print(f"  Epoch {epoch:02d}/{epochs} | "
              f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
              f"{metric_str} | {elapsed:.1f}s")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), os.path.join(save_path, "best_model.pt"))

    # ── Test evaluation ──
    print("\n  Running test evaluation...")
    model.load_state_dict(torch.load(os.path.join(save_path, "best_model.pt"),
                                      map_location=DEVICE))
    _, test_metrics = evaluate_epoch(model, loaders.get("test"), task_name, vocabs)
    history["test_metrics"] = {k: round(v, 4) for k, v in test_metrics.items()
                                 if isinstance(v, float)}
    history["model_params"] = total_params

    print(f"  Test metrics: {history['test_metrics']}")

    # ── Save history ──
    with open(os.path.join(save_path, "training_curves.json"), "w") as f:
        json.dump(history, f, indent=2)
    print(f"  Saved to {save_path}/\n")
    return history


# ─── CLI entry point ──────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Train NLP models")
    parser.add_argument("--model",   default="transformer",
                        choices=ALL_MODELS + ["all"], help="Model to train")
    parser.add_argument("--task",    default="sentiment",
                        choices=ALL_TASKS + ["all"], help="Task to train on")
    parser.add_argument("--epochs",  type=int, default=5)
    parser.add_argument("--subset",  type=int, default=None,
                        help="Limit dataset size (for quick tests)")
    parser.add_argument("--batch",   type=int, default=32)
    parser.add_argument("--lr",      type=float, default=1e-3)
    parser.add_argument("--debug",   action="store_true",
                        help="Quick test: 1 epoch, subset=50")
    parser.add_argument("--force",   action="store_true",
                        help="Retrain even if checkpoint already exists")
    args = parser.parse_args()

    if args.debug:
        args.epochs = 1
        args.subset = 50
        args.batch  = 8

    models = ALL_MODELS if args.model == "all" else [args.model]
    tasks  = ALL_TASKS  if args.task  == "all" else [args.task]

    for m in models:
        for t in tasks:
            train_model(m, t, epochs=args.epochs, subset=args.subset,
                        batch_size=args.batch, lr=args.lr, force=args.force)


if __name__ == "__main__":
    main()
