"""نفس الإنسان: تسعة محاور، لكل محور شبكة صغيرة أوزانها في weights/<المحور>.npz.

ثلاثة محاور تعلّمت من بيانات بشر (الشخصية والمشاعر والمرونة)، وخمسة من قواعد الدراسة
(التفكير والتنظيم والخبرات والدافعية والدفاع). مصدر كل محور محفوظ داخل ملفه في `source`.
والتاسع `brain` من أدمغة بشر وفئران: يعرف مركز المشاعر من جيناته، وهو مستقل لا يدخل في `live`.

المخرجات أرقام فقط، بلا جمل. وحدة المشاعر والسمات انحراف معياري: 0 هو المعتاد، و1 أعلى
منه بانحراف واحد. وما عداها بين 0 و1. هذا نموذج محاكاة، وليس أداة تشخيص.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from functools import lru_cache
from pathlib import Path

import numpy as np

WEIGHTS = Path(__file__).parent / "weights"
#: المشاعر التي قاستها بيانات البشر في الحدث وفي مرور الوقت معًا. لا اشمئزاز ولا مفاجأة: لا قياس لهما في الاثنين.
EMOTIONS = ("سعادة", "حزن", "خوف", "غضب", "توتر")
AXES = (
    "personality",
    "emotion",
    "resilience",
    "thinking",
    "regulation",
    "experience",
    "motivation",
    "defence",
    "brain",
)
PARAMS = ("skip", "w1", "b1", "w2", "b2")


class Net:
    """مسار خطي + طبقة tanh واحدة: y = x·skip + tanh(x·w1 + b1)·w2 + b2، على قيم مُعايَرة."""

    def __init__(self, arrays: dict[str, np.ndarray]) -> None:
        self.params = {k: arrays[k] for k in PARAMS}
        self.x_mean, self.x_std = arrays["x_mean"], arrays["x_std"]
        self.y_mean, self.y_std = arrays["y_mean"], arrays["y_std"]
        self.x_names = tuple(map(str, arrays["x_names"]))
        self.y_names = tuple(map(str, arrays["y_names"]))
        self.source = str(arrays["source"])

    @classmethod
    def load(cls, path: Path) -> Net:
        with np.load(path, allow_pickle=False) as f:
            return cls({k: f[k] for k in f.files})

    def predict(self, x: np.ndarray) -> np.ndarray:
        """x بشكل (N, عدد المدخلات) ← (N, عدد المخرجات)."""
        x = np.asarray(x, np.float32)
        if x.ndim != 2 or x.shape[1] != len(self.x_names):
            raise ValueError(f"المطلوب {len(self.x_names)} مدخلات {self.x_names}، والشكل {x.shape}")
        if not np.isfinite(x).all():
            raise ValueError("في المدخلات قيمة غير منتهية")
        return forward(self.params, (x - self.x_mean) / self.x_std)[1] * self.y_std + self.y_mean

    def __call__(self, *values: float) -> np.ndarray:
        return self.predict(np.array([values]))[0]


@lru_cache(maxsize=4)
def load_nets(folder: Path) -> dict[str, Net]:
    """الشبكات تُقرأ ولا تُعدَّل، فيتشاركها كل من حُمّل من المجلد نفسه."""
    return {axis: Net.load(folder / f"{axis}.npz") for axis in AXES}


def forward(p: dict[str, np.ndarray], x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    h = np.tanh(x @ p["w1"] + p["b1"])  # (N, H)
    return h, x @ p["skip"] + h @ p["w2"] + p["b2"]  # (N, Y)


@dataclass(frozen=True, slots=True)
class Person:
    """من هو. السمات الخمس بالانحراف المعياري عن متوسط الناس، والباقي بين 0 و1."""

    openness: float = 0.0
    conscientiousness: float = 0.0
    extraversion: float = 0.0
    agreeableness: float = 0.0
    neuroticism: float = 0.0
    negative_belief: float = 0.2  # معتقد سلبي جامد عن الذات أو الناس
    past_pain: float = 0.0  # شدة خبرة مؤلمة سابقة
    self_awareness: float = 0.5
    defence_rigidity: float = 0.2


@dataclass(frozen=True, slots=True)
class Event:
    """ما حدث، وفي أي ظرف. كل القيم بين 0 و1."""

    loss: float = 0.0
    threat: float = 0.0
    criticism: float = 0.0
    pleasant: float = 0.0
    ambiguity: float = 0.0
    reminder: float = 0.0  # تشابه الحدث مع الخبرة المؤلمة السابقة
    safety: float = 0.5
    support: float = 0.5
    sleep_loss: float = 0.0
    reappraisal: float = 0.3
    suppression: float = 0.0
    meaning: float = 0.5
    resources: float = 0.5
    feedback: float = 0.5
    values_fit: float = 0.5
    conflict: float = 0.2


def _check_unit(obj: Person | Event, skip: tuple[str, ...] = ()) -> None:
    for f in fields(obj):
        v = getattr(obj, f.name)
        if f.name not in skip and not 0 <= v <= 1:  # يرفض NaN أيضًا
            raise ValueError(f"{f.name} يجب أن يكون بين 0 و1، والقيمة {v}")


TRAITS = ("openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism")


@dataclass(slots=True)
class Nafs:
    """نفس شخص واحد، حالتها تتغير بالأحداث (`live`) وبمرور الوقت (`rest`)."""

    person: Person = field(default_factory=Person)
    folder: Path = WEIGHTS
    nets: dict[str, Net] = field(init=False, repr=False)
    baseline: np.ndarray = field(init=False)
    state: np.ndarray = field(init=False)
    debt: float = field(init=False, default=0.0)  # كلفة الدفاعات المؤجلة

    def __post_init__(self) -> None:
        _check_unit(self.person, skip=TRAITS)
        self.nets = load_nets(self.folder)
        # المعتاد عند هذا الشخص في كل شعور
        self.baseline = self.nets["personality"](*(getattr(self.person, t) for t in TRAITS))
        self.state = self.baseline.copy()

    def live(self, e: Event) -> dict[str, float]:
        """يمرّ الحدث بالمحاور بالترتيب، ويعيد ما جرى في كل محور."""
        _check_unit(e)
        p, unit = self.person, lambda v: np.clip(v, 0, 1)
        (sensitivity,) = unit(self.nets["experience"](p.past_pain, e.reminder, e.safety, e.support))
        grief, threat, joy = unit(
            self.nets["thinking"](
                e.loss, e.threat, e.criticism, e.pleasant, e.ambiguity, p.negative_belief, sensitivity
            )
        )
        felt = self.nets["emotion"](grief, threat, joy, p.extraversion, p.neuroticism, *self.state)
        left, shown = unit(self.nets["regulation"](e.sleep_loss, e.reappraisal, e.support, e.suppression))
        relief, cost = unit(
            self.nets["defence"](max(e.criticism, threat), p.self_awareness, p.defence_rigidity)
        )
        change = felt - self.state
        # التنظيم والدفاع يخففان صعود المشاعر المؤلمة وحدها. نصف الأثر حدّ أعلى للدفاع: راحته جزئية.
        painful = (np.arange(len(EMOTIONS)) > 0) & (change > 0)
        change = np.where(painful, change * left * (1 - relief / 2), change)
        self.state = self.state + change
        self.debt = float(min(1.0, self.debt + cost))
        drive, value_tension = unit(
            self.nets["motivation"](e.meaning, e.resources, e.feedback, e.values_fit, e.conflict)
        )
        return {
            "حساسية": float(sensitivity),
            "أسى مُدرَك": float(grief),
            "تهديد مُدرَك": float(threat),
            "سرور مُدرَك": float(joy),
            "المتبقي بعد التنظيم": float(left),
            "الظاهر للناس": float(shown),
            "راحة الدفاع": float(relief),
            "كلفة مؤجلة": self.debt,
            "إقبال": float(drive),
            "توتر القيم": float(value_tension),
            **self.feelings(),
        }

    def rest(
        self, hours: float = 2.0, event: float = 0.0, company: float = 0.0, tired: float = 0.0
    ) -> dict[str, float]:
        """يمرّ الوقت. الحدث والصحبة والتعب بالانحراف المعياري عن المعتاد."""
        if not 0 < hours <= 6:
            raise ValueError("الشبكة رأت فترات حتى 6 ساعات فقط؛ كرّر النداء لمدة أطول")
        net, away = self.nets["resilience"], self.state - self.baseline
        # يُطرح ما تتنبأ به الشبكة لمن هو في معتاده بلا حدث، فيبقى المعتاد نقطة ثابتة لا ينجرف عنها
        settled = net(*away, event, company, tired, hours) - net(*np.zeros(len(away) + 3), hours)
        self.state = self.baseline + settled
        self.state[EMOTIONS.index("توتر")] += self.debt / 2  # نصف الكلفة يُدفع كل فترة
        self.debt /= 2
        return self.feelings()

    def feelings(self) -> dict[str, float]:
        return {name: float(v) for name, v in zip(EMOTIONS, self.state, strict=True)}
