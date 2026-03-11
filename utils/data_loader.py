"""
data_loader.py
Unified dataset loading for all four NLP tasks using HuggingFace datasets.
Tasks: machine_translation, summarization, sentiment, ner
"""

import os
from datasets import load_dataset


TASK_CONFIGS = {
    "machine_translation": {
        "dataset": "opus_books",
        "config": "en-fr",
        "splits": {"train": "train", "validation": None, "test": None},
        "input_col": "translation",
        "src_lang": "en",
        "tgt_lang": "fr",
    },
    "summarization": {
        "dataset": "cnn_dailymail",
        "config": "3.0.0",
        "splits": {"train": "train", "validation": "validation", "test": "test"},
        "input_col": "article",
        "target_col": "highlights",
    },
    "sentiment": {
        "dataset": "imdb",
        "config": None,
        "splits": {"train": "train", "validation": None, "test": "test"},
        "input_col": "text",
        "target_col": "label",
    },
    "ner": {
        "dataset": "conll2003",
        "config": None,
        "splits": {"train": "train", "validation": "validation", "test": "test"},
        "input_col": "tokens",
        "target_col": "ner_tags",
    },
}

NER_LABEL_NAMES = [
    "O", "B-PER", "I-PER", "B-ORG", "I-ORG",
    "B-LOC", "I-LOC", "B-MISC", "I-MISC",
]


def load_task_data(task_name: str, subset_size: int = None, cache_dir: str = "data"):
    """
    Load dataset for a given task.
    Returns dict with keys: train, validation, test (each is a list of dicts).
    For machine_translation: items have 'src' and 'tgt' keys.
    For summarization: items have 'input' and 'target' keys.
    For sentiment: items have 'text' and 'label' keys.
    For ner: items have 'tokens' and 'labels' keys.
    """
    cfg = TASK_CONFIGS[task_name]
    os.makedirs(cache_dir, exist_ok=True)

    print(f"[DataLoader] Loading {task_name} dataset...")

    try:
        if cfg["config"]:
            raw = load_dataset(cfg["dataset"], cfg["config"], cache_dir=cache_dir, trust_remote_code=True)
        else:
            raw = load_dataset(cfg["dataset"], cache_dir=cache_dir, trust_remote_code=True)
    except Exception as e:
        print(f"[DataLoader] Warning: Could not load {cfg['dataset']}: {e}")
        print("[DataLoader] Generating synthetic data for demonstration...")
        return _generate_synthetic_data(task_name, subset_size or 200)

    result = {}

    for split_key, split_name in cfg["splits"].items():
        if split_name is None:
            # Use train split and carve out validation/test
            if "train" in raw:
                src = raw["train"]
                n = len(src)
                if task_name == "machine_translation":
                    v_start = int(0.8 * n)
                    t_start = int(0.9 * n)
                    if split_key == "validation":
                        src = src.select(range(v_start, t_start))
                    elif split_key == "test":
                        src = src.select(range(t_start, n))
                    else:
                        src = src.select(range(0, v_start))
                elif task_name == "sentiment":
                    # IMDB has only train/test, use test for both val and test
                    src = raw["test"]
                    half = len(src) // 2
                    if split_key == "validation":
                        src = src.select(range(0, half))
                    elif split_key == "test":
                        src = src.select(range(half, len(src)))
            else:
                result[split_key] = []
                continue
        else:
            if split_name not in raw:
                result[split_key] = []
                continue
            src = raw[split_name]

        # Apply subset
        if subset_size is not None:
            actual_size = min(subset_size, len(src))
            src = src.select(range(actual_size))

        # Normalize format
        items = _normalize(task_name, src, cfg)
        result[split_key] = items
        print(f"[DataLoader]   {split_key}: {len(items)} examples")

    return result


def _normalize(task_name, dataset_split, cfg):
    items = []
    if task_name == "machine_translation":
        for row in dataset_split:
            trans = row[cfg["input_col"]]
            items.append({"src": trans[cfg["src_lang"]], "tgt": trans[cfg["tgt_lang"]]})
    elif task_name == "summarization":
        for row in dataset_split:
            items.append({"input": row[cfg["input_col"]][:1000], "target": row[cfg["target_col"]]})
    elif task_name == "sentiment":
        for row in dataset_split:
            items.append({"text": row[cfg["input_col"]][:500], "label": row[cfg["target_col"]]})
    elif task_name == "ner":
        for row in dataset_split:
            items.append({"tokens": row[cfg["input_col"]], "labels": row[cfg["target_col"]]})
    return items


def _generate_synthetic_data(task_name, n):
    """Fallback synthetic data generator for offline environments."""
    import random
    random.seed(42)

    def split(data, ratios=(0.8, 0.1, 0.1)):
        n = len(data)
        t1 = int(n * ratios[0])
        t2 = int(n * (ratios[0] + ratios[1]))
        return {"train": data[:t1], "validation": data[t1:t2], "test": data[t2:]}

    if task_name == "machine_translation":
        sentences_en = [f"This is sentence number {i} in English." for i in range(n)]
        sentences_fr = [f"C'est la phrase numéro {i} en français." for i in range(n)]
        data = [{"src": e, "tgt": f} for e, f in zip(sentences_en, sentences_fr)]
    elif task_name == "summarization":
        data = [
            {"input": f"Long article text number {i}. " * 20, "target": f"Summary of article {i}."}
            for i in range(n)
        ]
    elif task_name == "sentiment":
        labels = [i % 2 for i in range(n)]
        texts = [
            f"This is a {'great' if l else 'terrible'} movie review number {i}."
            for i, l in enumerate(labels)
        ]
        data = [{"text": t, "label": l} for t, l in zip(texts, labels)]
    elif task_name == "ner":
        tag_map = {"O": 0, "B-PER": 1, "I-PER": 2, "B-ORG": 3, "I-ORG": 4,
                   "B-LOC": 5, "I-LOC": 6, "B-MISC": 7, "I-MISC": 8}
        data = []
        for i in range(n):
            tokens = ["John", "Smith", "works", "at", "Google", "in", "New", "York", "."]
            labels = [1, 2, 0, 0, 3, 0, 5, 6, 0]
            data.append({"tokens": tokens, "labels": labels})
    else:
        data = []

    return split(data)


def get_ner_labels():
    return NER_LABEL_NAMES
