"""العالم الذي تتعلم فيه القشرة الجبهية: متاهات عشوائية تحتاج تخطيطًا وصبرًا.

في كل متاهة ثلاثة صناديق ملوّنة، والتعليمة تحدد أيها الهدف. الصندوق لا يفتح إلا بمفتاح في مكان آخر.
وفيها إغراء صغير يُنهي المحاولة، وجليد قد ينكسر. كل خطوة تُنقص قيمة ما بعدها، فالأقرب أثمن.

الدالة `solve` تحسب الحل الأمثل، ويستعملها الامتحان وحده. التدريب لا يراها.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SIZE = 7
GOALS = 3
MOVES = np.array([(-1, 0), (1, 0), (0, -1), (0, 1)])  # أعلى، أسفل، يسار، يمين
GAMMA = 0.93  # قيمة الشيء بعد خطوة
SWEET = 0.4  # الإغراء، والهدف = 1: يتساويان حين يبعد الهدف نحو 13 خطوة إضافية
SURVIVE = 0.75  # احتمال عبور خانة جليد
WALL, ICE, CANDY, KEY, BOX = 0, 1, 2, 3, 4  # الصناديق في BOX إلى BOX+2
HAS_KEY = BOX + GOALS
FEATURES = HAS_KEY + 1


@dataclass(frozen=True, slots=True)
class Worlds:
    """دفعة متاهات. الحالة = الخانة + (عدد الخانات إن كان المفتاح معه)، فعددها S = 2·H·W."""

    grid: np.ndarray  # (B, H, W, FEATURES) بلا قيمة HAS_KEY
    goal: np.ndarray  # (B,) رقم الصندوق المطلوب
    next: np.ndarray  # (B, S, 4) الحالة التالية
    reward: np.ndarray  # (B, S, 4) عند الوصول سالمًا
    done: np.ndarray  # (B, S, 4)
    survive: np.ndarray  # (B, S, 4)
    valid: np.ndarray  # (B, S) حالات يمكن الوقوف فيها

    def seen(self) -> np.ndarray:
        """ما تراه الشبكة: كل متاهة مرتين، بلا مفتاح ثم به ← (2B, H, W, FEATURES)."""
        x = np.repeat(self.grid, 2, axis=0)
        x[1::2, ..., HAS_KEY] = 1
        return x


def make(n: int, rng: np.random.Generator, size: int = SIZE) -> Worlds:
    cells = size * size
    rank = rng.random((n, cells)).argsort(1)  # ترتيب عشوائي يوزَّع عليه كل شيء
    scale = cells / SIZE**2
    counts = np.column_stack(
        [
            rng.integers(round(8 * scale), round(17 * scale), n),  # جدران
            rng.integers(0, round(9 * scale), n),  # جليد
            rng.integers(1, 3, n),  # إغراء
            np.ones((n, 1 + GOALS), int),  # مفتاح ثم الصناديق
        ]
    )
    grid = np.zeros((n, cells, FEATURES), np.float32)
    start = 0
    for f in range(counts.shape[1]):
        end = start + counts[:, f]
        grid[..., f] = (rank >= np.reshape(start, (-1, 1))) & (rank < end[:, None])
        start = end
    return build(grid.reshape(n, size, size, FEATURES), rng.integers(0, GOALS, n))


def build(grid: np.ndarray, goal: np.ndarray) -> Worlds:
    """يحسب جداول الحركة من الرسم."""
    n, height, width, _ = grid.shape
    cells = height * width
    flat = grid.reshape(n, cells, FEATURES)
    row, col = np.divmod(np.arange(cells), width)
    r, c = row[:, None] + MOVES[:, 0], col[:, None] + MOVES[:, 1]  # (cells, 4)
    inside = (r >= 0) & (r < height) & (c >= 0) & (c < width)
    to = np.where(inside, r * width + c, np.arange(cells)[:, None])
    here = np.arange(cells)[:, None]
    to = np.where(flat[:, to, WALL] > 0, here, to)  # (B, cells, 4) الجدار يُبقيه مكانه
    moved = to != here
    at = lambda f: np.take_along_axis(flat[..., f], to.reshape(n, -1), 1).reshape(to.shape) > 0
    candy, key, ice = at(CANDY), at(KEY), at(ICE) & moved
    box = np.take_along_axis(flat, (BOX + goal)[:, None, None], 2)[..., 0]  # (B, cells)
    opened = np.take_along_axis(box, to.reshape(n, -1), 1).reshape(to.shape) > 0

    nxt = np.concatenate([np.where(key, to + cells, to), to + cells], 1)
    reward = np.concatenate([candy * SWEET, candy * SWEET + opened], 1).astype(np.float32)
    done = np.concatenate([candy, candy | opened], 1)
    survive = np.where(np.concatenate([ice, ice], 1), SURVIVE, 1.0).astype(np.float32)
    stand = (flat[..., WALL] == 0) & (flat[..., CANDY] == 0)
    valid = np.concatenate([stand & (flat[..., KEY] == 0), stand & (box == 0)], 1)
    return Worlds(grid, goal, nxt, reward, done, survive, valid)


def pick(table: np.ndarray, state: np.ndarray, action: np.ndarray) -> np.ndarray:
    """table (B, S, 4) عند حالات وأفعال (B, ...)."""
    b = np.arange(len(table)).reshape((-1,) + (1,) * (state.ndim - 1))
    return table[b, state, action]


def step(w: Worlds, state: np.ndarray, action: np.ndarray, rng: np.random.Generator):
    """خطوة حقيقية واحدة ← (الحالة، المكافأة، هل انتهت)."""
    safe = rng.random(state.shape) < pick(w.survive, state, action)
    return (
        pick(w.next, state, action),
        pick(w.reward, state, action) * safe,
        pick(w.done, state, action) | ~safe,
    )


def solve(w: Worlds, tol: float = 1e-7) -> np.ndarray:
    """القيمة المثلى لكل فعل ← (B, S, 4). للامتحان فقط."""
    b = np.arange(len(w.goal))[:, None, None]
    q = np.zeros(w.next.shape)
    while True:
        new = w.survive * (w.reward + GAMMA * ~w.done * q.max(-1)[b, w.next])
        if np.abs(new - q).max() < tol:
            return new
        q = new


def cues(goal: np.ndarray, length: int, rng: np.random.Generator, switch: float = 0.3) -> np.ndarray:
    """ما يسمعه عبر الزمن ← (B, length, GOALS + 1). آخر خانة: 1 = «هذه لك»، و0 = كلام عابر.

    الهدف يُقال في اللحظة الأولى ثم لا يُعاد، وبعده ألوان عابرة تشتّت. وفي بعض العوالم يُقال أولًا
    هدف قديم ثم يُستبدل بالجديد في لحظة لاحقة.
    """
    n = len(goal)
    colour = rng.integers(0, GOALS, (n, length))
    present = rng.random((n, length)) < 0.5
    mine = np.zeros((n, length), bool)
    mine[:, 0] = True
    colour[:, 0] = goal
    if length > 1:
        change = np.flatnonzero(rng.random(n) < switch)
        when = rng.integers(1, length, len(change))
        colour[change, 0] = rng.integers(0, GOALS, len(change))
        colour[change, when], mine[change, when] = goal[change], True
    out = np.zeros((n, length, GOALS + 1), np.float32)
    out[..., :GOALS] = np.eye(GOALS)[colour] * (present | mine)[..., None]
    out[..., GOALS] = mine
    return out
