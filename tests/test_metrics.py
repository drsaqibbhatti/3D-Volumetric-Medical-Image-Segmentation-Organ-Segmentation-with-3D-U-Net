import numpy as np
from med3d.training.metrics import dice_score, iou_score


def test_metrics_perfect():
    a = np.zeros((8, 8, 8), dtype=np.uint8)
    a[2:4, 2:4, 2:4] = 1
    assert dice_score(a, a) > 0.999
    assert iou_score(a, a) > 0.999
