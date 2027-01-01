"""Which champion each carousel unit is: the unit's colours in three height bands (Lab histograms) under a linear
classifier. The first view of the ring names the units at once; up to VIEWS views of the same unit are then averaged.

Weights: data/carousel-champions.npz, built by TFT-claude/experiments/carousel-champions/build2.py from 2,162 units named
by eye. On games left out of the training (1,319 units of 140 carousels): 96% named right from one view, 99% from three;
a unit it is not sure of stays unread. A champion it never learned can still get a wrong name."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

DATA = Path(__file__).resolve().parents[1] / 'data' / 'carousel-champions.npz'
SIZE = (140, 165)                    # a unit's picture (1080p): 70 px to each side of its item marker, 10 above to 155 below
BINS, BANDS = (8, 14, 14), 3
VIEWS = 5                            # views of one unit averaged, at most
_yy, _xx = np.mgrid[0:SIZE[1], 0:SIZE[0]]
_X = _xx - SIZE[0] / 2


def unit_crop(frame, marker):
    """The unit under an item marker, RGB at 1080p size, or None when it is cut off by the edge."""
    h, w = frame.shape[:2]
    s = h / 1080
    x, y = w / 2 + (marker[0] - 960) * s, marker[1] * s
    y0, y1, x0, x1 = round(y - 10 * s), round(y + 155 * s), round(x - 70 * s), round(x + 70 * s)
    if y0 < 0 or x0 < 0 or y1 > h or x1 > w:
        return None
    c = frame[y0:y1, x0:x1]
    return c if c.shape[:2] == SIZE[::-1] else cv2.resize(c, SIZE, interpolation=cv2.INTER_AREA if s > 1 else cv2.INTER_LINEAR)


def colours(crop):
    """The unit's colours, top to feet, as one unit vector. The pale ground counts little."""
    L = cv2.cvtColor(crop.astype(np.float32) / 255, cv2.COLOR_RGB2Lab)
    W = np.exp(-(_X / 26.) ** 2 - ((_yy - 95) / 34.) ** 2) * (_yy > 53)
    ground = (L[..., 0] > 52) & (L[..., 1] > -8) & (L[..., 1] < 28) & (L[..., 2] > 8) & (L[..., 2] < 62)
    W = W * np.where(ground, .04, 1)
    q = [np.clip(v * n, 0, n - .01).astype(int) for v, n in
         zip((L[..., 0] / 100, (L[..., 1] + 70) / 140, (L[..., 2] + 70) / 140), BINS)]
    at, out = np.ravel_multi_index(q, BINS).ravel(), []
    for p in range(BANDS):
        band = W * np.exp(-((_yy - (75 + 40 * p / (BANDS - 1))) / 18.) ** 2)
        H = np.bincount(at, band.ravel(), minlength=int(np.prod(BINS))).reshape(BINS)
        for ax in range(3):
            H = .5 * H + .25 * np.roll(H, 1, ax) + .25 * np.roll(H, -1, ax)
        out.append(np.sqrt(H.ravel() / (H.sum() + 1e-6)))
    v = np.concatenate(out)
    return (v / (np.linalg.norm(v) + 1e-9)).astype(np.float32)


@lru_cache(maxsize=1)
def model():
    """(names, weights, mean, the lead a name needs), or None without the file."""
    if not DATA.exists():
        return None
    from tft_player.catalog import CATALOG
    z = np.load(DATA, allow_pickle=False)
    names = [str(n) for n in z['names']]
    keep = [i for i, n in enumerate(names) if CATALOG.unit(n)]   # (another set's names are left out)
    return ([names[i] for i in keep], z['weights'][:, keep].astype(np.float32), z['mean'][keep], float(z['lead']))


def classify(scores, m):
    """The name a unit's scores give (one view's, or the mean of several views')."""
    first, second = np.argsort(-scores)[:2]
    lead = float(scores[first] - scores[second])
    return {'champion': m[0][first] if lead >= m[3] else None, 'candidate': m[0][first],
            'score': round(float(scores[first]), 3), 'lead': round(lead, 3)}


def unit_scores(frame, markers):
    """Each marker's unit scored against every known champion; None for a unit cut off by the edge."""
    m = model()
    crops = [unit_crop(frame, marker) if m else None for marker in markers]
    return [None if c is None else colours(c) @ m[1] + m[2] for c in crops]


class Offer(list):
    def __init__(self, markers, reads, scores=()):
        super().__init__(markers)
        self.champions, self.scores = reads, list(scores)


def read_offer(frame, markers):
    scores = unit_scores(frame, markers)
    return Offer(markers, [{'champion': None, 'candidate': None, 'score': 0., 'lead': 0.} if s is None
                           else classify(s, model()) for s in scores], scores)
