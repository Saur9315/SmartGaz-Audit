import math

import numpy as np
import pytest

from src.data import schema as S
from src.evaluation.metrics import (
    confusion_at_k,
    evaluate_ranking,
    lift_at_k,
    pr_auc,
    precision_at_k,
    recall_at_k,
    top_k_mask,
)
from src.evaluation.validation import split_examples

Y = np.array([1, 0, 1, 0, 0, 0, 1, 0, 0, 0])
SCORES = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0])


def test_precision_recall_lift_at_k():
    assert precision_at_k(Y, SCORES, 3) == pytest.approx(2 / 3)
    assert recall_at_k(Y, SCORES, 3) == pytest.approx(2 / 3)
    assert lift_at_k(Y, SCORES, 3) == pytest.approx((2 / 3) / 0.3)


def test_k_larger_than_n_uses_everyone():
    assert precision_at_k(Y, SCORES, 100) == pytest.approx(0.3)
    assert recall_at_k(Y, SCORES, 100) == 1.0


def test_ties_are_stable():
    mask = top_k_mask([0.5, 0.5, 0.5], 2)
    assert mask.tolist() == [True, True, False]


def test_single_class_metrics_are_nan():
    assert math.isnan(pr_auc([0, 0, 0], [0.1, 0.2, 0.3]))
    assert math.isnan(recall_at_k([0, 0, 0], [0.1, 0.2, 0.3], 2))


def test_confusion_matrix_at_k():
    cm = confusion_at_k(Y, SCORES, 3)
    assert cm.sum() == len(Y)
    assert cm[1, 1] == 2  # TP
    assert cm[0, 1] == 1  # FP


def test_evaluate_ranking_structure():
    m = evaluate_ranking(Y, SCORES, [3, 5])
    assert set(m) == {"n", "n_positive", "base_rate", "pr_auc", "roc_auc", "at_k"}
    assert m["at_k"]["3"]["precision"] == pytest.approx(2 / 3)
    assert m["n_positive"] == 3


def test_time_split_has_no_overlap_and_test_is_later(pipeline_data):
    ex, split = pipeline_data.examples, pipeline_data.split
    assert split.strategy == "time"
    assert set(split.train_idx).isdisjoint(split.test_idx)
    assert ex.meta.loc[split.train_idx, S.AS_OF].max() < ex.meta.loc[split.test_idx, S.AS_OF].min()


def test_subscriber_split_when_no_dates(pipeline_data):
    ex = pipeline_data.examples
    ex.meta[S.INSPECTION_DATE] = None
    split = split_examples(ex, 0.3, seed=0)
    assert split.strategy == "subscriber"
    train_subs = set(ex.meta.loc[split.train_idx, S.SUBSCRIBER_ID])
    test_subs = set(ex.meta.loc[split.test_idx, S.SUBSCRIBER_ID])
    assert train_subs.isdisjoint(test_subs)
