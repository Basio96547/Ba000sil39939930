"""القشرة الجبهية المدرَّبة: تسمع التعليمة، وتفكر، ثم تختار.

    from pfc.cortex import Prefrontal
    c = Prefrontal.load()
    c.hear(cue)                          # في كل لحظة، والهدف يُقال مرة واحدة
    d = c.decide(grid, has_key, cell)    # الفعل، والثقة، وعدد خطوات التفكير

كل شيء دفعات: الصف الواحد عالم واحد. والاختيار دائمًا هو الفعل الأعلى قيمة في تقديرها. والقاعدة
المكتوبة الوحيدة: يكفي التفكير حين تبلغ ثقتها `ENOUGH` في أمرين معًا، أن اختيارها صائب وأن تقديرها
للعواقب استقر. وأول ما تفحصه هو اندفاعها.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pfc import net
from pfc.world import FEATURES, HAS_KEY

WEIGHTS = Path(__file__).parent / "weights" / "pfc.npz"
ENOUGH = 0.95  # الثقة التي تكفي للتصرف
PATIENCE = 40  # أقصى خطوات تفكير


def thoughts(p: net.Params, x: np.ndarray, m: np.ndarray) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """يولّد (القيم، ما تراه المراقبة) لكل خانة: الاندفاع أولًا، ثم بعد كل خطوة تفكير.

    المراقبة لا ترى العالم. ترى نشاط المخطِّط في الخانة، وقيمه الأربع وتغيّرها منذ الخطوة السابقة، وتقدّم
    الخيار الأول على البقية، وكم ما زال نشاطه يتحرك هنا وفي الجوار وفي المجمل.
    """
    e = net.plan_input(p, x, m)
    h = np.zeros(e.shape[:3] + (p["plan_q"].shape[0],), e.dtype)
    q = net.mlp_forward(p, "habit", net.look_around(x))[0].reshape(x.shape[:3] + (4,))
    change, moving = np.zeros_like(q), np.zeros(x.shape[:3] + (1,), e.dtype)
    while True:
        lead = np.sort(q, -1)
        around = net.gather(moving).reshape(x.shape[:3] + (5,))
        whole = np.broadcast_to(moving.mean((1, 2), keepdims=True), moving.shape)
        yield q, np.concatenate([h, q, change, lead[..., 3:] - lead[..., :3], around, whole], 3)
        last = h
        h, _ = net.think(p, e, h)
        moving = np.sqrt(((h - last) ** 2).mean(3, keepdims=True))
        new = net.values(p, h)
        q, change = new, new - q


def confidence(p: net.Params, inner: np.ndarray) -> np.ndarray:
    """ما ولّدته thoughts (..., خلايا المخطِّط + SIGNALS) ← (..., 2): الاختيار صائب، والتقدير استقر."""
    return net.sigmoid(net.mlp_forward(p, "meta", inner)[0])


@dataclass(frozen=True, slots=True)
class Decision:
    action: np.ndarray  # (N,) 0 أعلى، 1 أسفل، 2 يسار، 3 يمين
    confidence: np.ndarray  # (N,) احتمال أن الاختيار صائب
    thoughts: np.ndarray  # (N,) 0 = تصرّف باندفاعه
    values: np.ndarray  # (N, 4) العائد المتوقع لكل فعل


class Prefrontal:
    def __init__(self, params: net.Params) -> None:
        self.p = params
        self.memory: np.ndarray | None = None

    @classmethod
    def load(cls, path: Path = WEIGHTS) -> Prefrontal:
        with np.load(path, allow_pickle=False) as f:
            return cls({k: f[k] for k in f.files})

    def hear(self, cue: np.ndarray) -> None:
        """cue (N, GOALS + 1)."""
        cue = np.asarray(cue, np.float32)
        if cue.ndim != 2 or cue.shape[1] != net.CUE:
            raise ValueError(f"المطلوب (N, {net.CUE})، والشكل {cue.shape}")
        if self.memory is None:
            self.memory = np.zeros((len(cue), self.p["mem_h"].shape[0]), np.float32)
        self.memory, _ = net.memory_step(self.p, cue, self.memory)

    def decide(self, grid: np.ndarray, has_key: np.ndarray, cell: np.ndarray) -> Decision:
        """grid (N, H, W, FEATURES)، وhas_key وcell (N,)."""
        if self.memory is None:
            raise ValueError("لم تسمع تعليمة بعد: نادِ hear أولًا")
        if grid.ndim != 4 or grid.shape[3] != FEATURES or len(grid) != len(self.memory):
            raise ValueError(f"المطلوب ({len(self.memory)}, H, W, {FEATURES})، والشكل {grid.shape}")
        x = np.array(grid, np.float32)
        x[..., HAS_KEY] = np.reshape(has_key, (-1, 1, 1))
        n, rows = len(x), np.arange(len(x))
        used = np.full(n, -1)
        values, sure = np.zeros((n, 4), np.float32), np.zeros(n, np.float32)
        for k, (q, inner) in enumerate(thoughts(self.p, x, self.memory)):
            open_ = used < 0
            now = confidence(self.p, inner.reshape(n, -1, inner.shape[-1])[rows, cell])
            values[open_] = q.reshape(n, -1, 4)[rows, cell][open_]
            sure[open_] = now[open_, 0]
            used[open_ & ((now.min(1) >= ENOUGH) | (k == PATIENCE))] = k
            if (used >= 0).all():
                return Decision(values.argmax(1), sure, used, values)
        raise AssertionError("لا يُبلغ")
