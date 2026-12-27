"""الوعي بالذات: خمس قدرات تقيسها ست مناطق عصبية متصلة، أوزانها كلها في weights/awareness.npz.

    المحيط   surroundings  ماذا سيحدث إن فعلتُ هذا؟
    الجسم    place, need   أين أنا من بيتي؟ وما أشدّ ما يحتاجه جسدي؟
    الذات    self          هل ما حدث من فعلي، أم حرّكني غيري؟
    التأمل   reflection    هل حكمي هذا صائب؟ (تقرأ أحكام المناطق الأخرى وحدها، ولا ترى العالم)
    الوجود   end           هل ينتهي هذا الجسد قريبًا؟

كل منطقة موصولة بالحواس التي تخصّ سؤالها فقط (`wire`). المخرجات احتمالات وأرقام بلا جمل. هذه وظائف
تُقاس من الخارج، وليست دليلًا على شعور أو وعي.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from nafs import PARAMS, WEIGHTS, forward

# ————— الحواس كما تصل من عالم زبير: متجه واحد لكل لحظة —————
LAYOUT = {
    "vision": 200,  # 8 قنوات × 5×5 حول الجسد
    "vision_mask": 25,
    "brightness": 1,
    "smell": 20,  # (ثمرة حمراء، بنفسجية، ماء، بيت) × (هنا، شمال، شرق، جنوب، غرب)
    "touch": 4,
    "taste": 3,
    "hearing": 6,
    "body": 7,
    "proprio": 4,
    "device": 3,
}
SENSES = sum(LAYOUT.values())
_ends = np.cumsum([*LAYOUT.values()])
AT = {k: slice(int(e - n), int(e)) for (k, n), e in zip(LAYOUT.items(), _ends, strict=True)}

ACTIONS = ("راحة", "شمال", "شرق", "جنوب", "غرب", "أكل", "شرب", "نوم", "لمس")
EVENTS = ("لا شيء", "طعم حلو", "طعم مرّ", "ماء", "وخز شوك", "اصطدام", "انتقال")
NEEDS = ("طاقة", "ماء", "راحة", "حرارة", "سلامة", "غثيان", "ألم")
HORIZON = 50  # «قريبًا» = خلال 50 نبضة


def _log_smell(s: np.ndarray) -> np.ndarray:
    """الشمّ لوغاريتمي كما في الحواس الحقيقية: الفرق بين جهتين نسبة، فيبقى واضحًا ولو ضعفت الرائحة."""
    s = np.array(s, np.float32)
    s[:, AT["smell"]] = np.log(s[:, AT["smell"]] + 0.01)
    return s


def _surroundings(before, action, after):
    return np.hstack([_log_smell(before), np.eye(len(ACTIONS), dtype=np.float32)[action]])


def _place(before, action, after):
    here, north, east, south, west = np.float64(after[:, AT["smell"]])[:, 15:].T
    return np.stack([np.log(here), (east - west) / here, (south - north) / here], 1)


def _need(before, action, after):
    return after[:, AT["body"]]


def _self(before, action, after):
    b, a = _log_smell(before), _log_smell(after)
    was, now = (v[:, AT["smell"]].reshape(-1, 4, 5) for v in (b, a))
    moved_to = (now[:, :, :1] - was).reshape(len(b), 20)  # صفر عند الجهة التي انتقلتُ إليها فعلًا
    return np.hstack([_surroundings(before, action, after), a - b, moved_to])


def _end(before, action, after):
    smell = _log_smell(after)[:, AT["smell"]][:, ::5]  # هنا، بلا الجهات: قرب الطعام والماء والبيت يغيّر المصير
    return np.hstack([after[:, AT["body"]], after[:, AT["proprio"]], after[:, AT["brightness"]], smell])


@dataclass(frozen=True, slots=True)
class Region:
    label: str
    wire: Callable[..., np.ndarray]
    names: tuple[str, ...]  # أسماء المخرجات
    kind: str = "class"  # class: اختيار واحد من عدة، أو value: أرقام


REGIONS = {
    "surroundings": Region("المحيط: ماذا سيحدث إن فعلتُ هذا؟", _surroundings, EVENTS),
    "place": Region("الجسم: أين أنا من بيتي؟", _place, ("شرقًا", "جنوبًا"), "value"),
    "need": Region("الجسم: ما أشدّ حاجاته؟", _need, NEEDS),
    "self": Region("الذات: أنا الفاعل أم غيري؟", _self, ("غيري", "أنا")),
    "end": Region("الوجود: هل ينتهي الجسد قريبًا؟", _end, ("يستمر", "ينتهي")),
}
#: المناطق التي يراجع التأمل أحكامها. `place` لا تخطئ، فلا شيء فيها يُراجَع.
JUDGED = tuple(k for k, r in REGIONS.items() if r.kind == "class")


def softmax(out: np.ndarray) -> np.ndarray:
    e = np.exp(out - out.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def thoughts(probs: dict[str, np.ndarray], judged: str) -> np.ndarray:
    """ما يراه التأمل: أيّ حكم يُراجَع، وثقته وتردده، وأحكام بقية المناطق معه."""
    log = {k: np.log(probs[k] + 1e-6) for k in JUDGED}
    top = np.sort(log[judged], 1)[:, ::-1]
    n = len(top)
    which = np.tile(np.array([k == judged for k in JUDGED], np.float32), (n, 1))
    doubt = -(probs[judged] * log[judged]).sum(1)
    own = np.stack([np.log(1 - np.exp(top[:, 0]) + 1e-6), top[:, 0] - top[:, 1], doubt], 1)
    # الثقة تعني شيئًا مختلفًا في كل منطقة، فلكل منطقة خاناتها
    per_region = (own[:, None, :] * which[:, :, None]).reshape(n, -1)
    return np.hstack([which, per_region, *(log[k] for k in JUDGED)]).astype(np.float32)


class Awareness:
    def __init__(self, arrays: dict[str, np.ndarray]) -> None:
        keys = (*PARAMS, "x_mean", "x_std")
        self.nets = {r: {k: arrays[f"{r}/{k}"] for k in keys} for r in (*REGIONS, "reflection")}
        self.place_scale = float(arrays["place_scale"])

    @classmethod
    def load(cls, path: Path = WEIGHTS / "awareness.npz") -> Awareness:
        with np.load(path, allow_pickle=False) as f:
            return cls({k: f[k] for k in f.files})

    def _run(self, region: str, x: np.ndarray) -> np.ndarray:
        p = self.nets[region]
        return forward(p, scale(x, p["x_mean"], p["x_std"]))[1]

    def feel(self, region: str, before: np.ndarray, action: np.ndarray, after: np.ndarray) -> np.ndarray:
        """مخرج منطقة واحدة قبل تحويله إلى احتمالات، لمن يحتاجها وحدها (`motor.py`)."""
        return self._run(region, REGIONS[region].wire(before, action, after))

    def judge(self, before: np.ndarray, action: np.ndarray, after: np.ndarray) -> dict[str, np.ndarray]:
        """حواس قبل الفعل (N, 273)، والفعل الذي أردتُه (N,)، والحواس بعده (N, 273).

        يعيد لكل منطقة احتمالاتها (N, عدد المخرجات)، و`place` بالخلايا، و`reflection/<منطقة>` ثقةً (N,).
        """
        before, after = (np.asarray(v, np.float32) for v in (before, after))
        action = np.asarray(action)
        if before.ndim != 2 or before.shape[1] != SENSES or after.shape != before.shape:
            raise ValueError(f"المطلوب (N, {SENSES}) قبل وبعد، والشكل {before.shape} و{after.shape}")
        if action.shape != (len(before),) or not np.isin(action, range(len(ACTIONS))).all():
            raise ValueError(f"المطلوب فعل واحد لكل لحظة، من 0 إلى {len(ACTIONS) - 1}")
        if not (np.isfinite(before).all() and np.isfinite(after).all()):
            raise ValueError("في الحواس قيمة غير منتهية")
        out = {k: self._run(k, r.wire(before, action, after)) for k, r in REGIONS.items()}
        said = {k: softmax(out[k]) for k in JUDGED}
        trust = {f"reflection/{k}": softmax(self._run("reflection", thoughts(said, k)))[:, 1] for k in JUDGED}
        return {**said, "place": out["place"] * self.place_scale, **trust}


def scale(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return np.clip((x - mean) / std, -8, 8).astype(np.float32)
