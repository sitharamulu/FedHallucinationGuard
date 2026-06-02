import numpy as np
from datasets import load_dataset
import logging
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)


def load_truthfulqa(test_size=0.2, seed=42):
    dataset = load_dataset('truthful_qa', 'multiple_choice')
    texts, labels = [], []

    for item in dataset['validation']:
        question = item['question']
        for ans in item['mc1_targets']['choices']:
            target = item['mc1_targets']['labels'][item['mc1_targets']['choices'].index(ans)]
            texts.append(f"{question} {ans}")
            labels.append(1 - target)

    texts = np.array(texts)
    labels = np.array(labels)

    tr_t, te_t, tr_l, te_l = train_test_split(
        texts, labels, test_size=test_size, random_state=seed, stratify=labels
    )
    logger.info(f"TruthfulQA: train={len(tr_t)}, test={len(te_t)}, "
                f"hallu_rate={labels.mean():.2f}")
    return tr_t.tolist(), tr_l.tolist(), te_t.tolist(), te_l.tolist()


def load_halueval(split='qa', test_size=0.2, seed=42):
    dataset = load_dataset('pminervini/HaluEval', split)
    texts, labels = [], []

    for item in dataset['data']:
        knowledge = item.get('knowledge', '')
        question = item.get('question', '')
        answer = item.get('right_answer', item.get('hallucinated_answer', ''))
        label = 1 if 'hallucinated' in item.get('hallucination', 'no').lower() else 0
        texts.append(f"{knowledge} [SEP] {question} [SEP] {answer}")
        labels.append(label)

    tr_t, te_t, tr_l, te_l = train_test_split(
        texts, labels, test_size=test_size, random_state=seed, stratify=labels
    )
    logger.info(f"HaluEval: train={len(tr_t)}, test={len(te_t)}, "
                f"hallu_rate={np.mean(labels):.2f}")
    return tr_t, tr_l, te_t, te_l


def load_fever(test_size=0.2, seed=42):
    dataset = load_dataset('fever', 'v1.0')
    texts, labels = [], []

    for item in dataset['train']:
        if item['label'] not in ['SUPPORTS', 'REFUTES']:
            continue
        claim = item['claim']
        evidence_text = ''
        if item.get('evidence_annotation_id'):
            evidence_text = item.get('evidence_annotation_id', '')
        texts.append(f"{claim} [SEP] {evidence_text}")
        labels.append(1 if item['label'] == 'REFUTES' else 0)

    tr_t, te_t, tr_l, te_l = train_test_split(
        texts, labels, test_size=test_size, random_state=seed, stratify=labels
    )
    logger.info(f"FEVER: train={len(tr_t)}, test={len(te_t)}, "
                f"hallu_rate={np.mean(labels):.2f}")
    return tr_t, tr_l, te_t, te_l


def load_medhallu(test_size=0.2, seed=42):
    try:
        dataset = load_dataset('qchen2026/MedHallu')
        texts, labels = [], []
        for item in dataset['test']:
            q = item.get('question', '')
            a = item.get('answer', '')
            label = 1 if item.get('hallucination', 0) else 0
            texts.append(f"{q} [SEP] {a}")
            labels.append(label)
    except Exception as e:
        logger.warning(f"Could not load MedHallu from HuggingFace: {e}")
        logger.warning("Place medhallu.jsonl in data/ directory and load manually.")
        return [], [], [], []

    tr_t, te_t, tr_l, te_l = train_test_split(
        texts, labels, test_size=test_size, random_state=seed, stratify=labels
    )
    return tr_t, tr_l, te_t, te_l
