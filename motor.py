"""الحركة: منطقة تختار فعل الجسد. لكل حاجة من حاجات الجسد السبع خلاياها، والأوزان في weights/motor.npz.

قبل كل خطوة يُنظر في الأفعال التسعة كلها. لكل فعل يتوقع الوعي (`awareness.py`) ما سيحدث، ثم تقدّر خلايا كل حاجة
كم يريحها هذا الفعل في النبضات القادمة. والمختار أكبرها مجموعًا.

لا قاعدة هنا تقول «كُل الأحمر» أو «نَم في البيت»: التقدير متعلَّم من راحة جسد زبير وحدها (`train_motor.py`).
المخرج رقم فعل، وليس دليلًا على رغبة أو شعور.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from awareness import ACTIONS, AT, EVENTS, NEEDS, SENSES, Awareness, softmax
from nafs import WEIGHTS, Net

KINDS = ("راحة", "مشي", "أكل", "شرب", "نوم", "لمس")
KIND_OF = np.array([0, 1, 1, 1, 1, 2, 3, 4, 5])  # نوع كل فعل من ACTIONS: الجهات الأربع نوع واحد
SMELLS = ("ثمرة حمراء", "ثمرة بنفسجية", "ماء", "بيت")
#: ما يصل المنطقة عن كل فعل. لا يُذكر اسم الجهة، بل ما فيها: فما يتعلّمه شمالًا يعرفه جنوبًا.
WIRE = {
    "الفعل": KINDS,
    "الوعي بالمحيط": EVENTS,  # ماذا سيحدث إن فعلتُ هذا؟
    "الوعي بالجسم": NEEDS,  # ما أشدّ ما يحتاجه جسدي؟
    "الوعي بالوجود": ("ينتهي",),
    "الشم هنا": SMELLS,
    "الشم إلى هناك": SMELLS,  # كم تزيد الرائحة في جهة الفعل
    "الجسد": NEEDS,
    "الضوء": ("ضوء",),
    "تحته": ("بيت",),
}
X_NAMES = tuple(f"{part}: {name}" for part, names in WIRE.items() for name in names)
FROM_AWARENESS = np.array([n.startswith("الوعي") for n in X_NAMES])
_SHELTER_HERE = AT["vision"].start + 3 * 25 + 12  # قناة البيت، والخلية التي يقف عليها


def options(mind: Awareness, senses: np.ndarray) -> np.ndarray:
    """ما يُعرف عن كل فعل قبل فعله: (N, 273) ← (N, 9, عدد المدخلات)، بترتيب X_NAMES."""
    n, a = len(senses), len(ACTIONS)
    act = np.tile(np.arange(a), n)
    each = np.repeat(senses, a, 0)
    event = softmax(mind.feel("surroundings", each, act, each)).reshape(n, a, -1)
    need, end = (softmax(mind.feel(r, senses, act[:n], senses)) for r in ("need", "end"))
    smell = np.log(senses[:, AT["smell"]].reshape(n, len(SMELLS), 5) + 0.01)
    toward = np.zeros((n, a, len(SMELLS)), np.float32)
    toward[:, 1:5] = (smell[:, :, 1:] - smell[:, :, :1]).transpose(0, 2, 1)

    def same(v: np.ndarray) -> np.ndarray:  # ما لا يختلف من فعل إلى آخر
        return np.broadcast_to(v[:, None], (n, a, v.shape[1]))

    parts = [
        np.broadcast_to(np.eye(len(KINDS), dtype=np.float32)[KIND_OF], (n, a, len(KINDS))),
        event,
        same(need),
        same(end[:, 1:]),
        same(smell[:, :, 0]),
        toward,
        same(senses[:, AT["body"]]),
        same(senses[:, AT["brightness"]]),
        same(senses[:, _SHELTER_HERE, None]),
    ]
    return np.concatenate(parts, 2).astype(np.float32)


class Motor:
    """الأوزان في الرام من أول التحميل: لا يُقرأ ملف أثناء الحياة."""

    def __init__(self, net: Net, mind: Awareness) -> None:
        self.net, self.mind = net, mind

    @classmethod
    def load(cls, path: Path = WEIGHTS / "motor.npz") -> Motor:
        return cls(Net.load(path), Awareness.load())

    def relief(self, x: np.ndarray) -> np.ndarray:
        """كم يريح كل فعل كل حاجة: (N, 9, عدد المدخلات) ← (N, 9, 7)."""
        return self.net.predict(x.reshape(-1, x.shape[-1])).reshape(*x.shape[:-1], len(NEEDS))

    def decide(self, senses: np.ndarray) -> np.ndarray:
        """حواس (N, 273) ← رقم الفعل في ACTIONS لكل صف (N,)."""
        senses = np.asarray(senses, np.float32)
        if senses.ndim != 2 or senses.shape[1] != SENSES or not np.isfinite(senses).all():
            raise ValueError(f"المطلوب (N, {SENSES}) قيم منتهية، والشكل {senses.shape}")
        return self.relief(options(self.mind, senses)).sum(2).argmax(1)
