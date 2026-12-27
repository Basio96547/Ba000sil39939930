"""الحُصين: يحفظ ما جرى، ويستدعيه من بعض تفاصيله، ويركّب منه ما لم يقع بعد.

مبدؤه من حُصين زبير: الذكرى تُحفظ كاملة من مرة واحدة بلا تدريب، والتوقّع وحده يتعلّم. في
weights/hippocampus.npz شبكتان: `year` تتوقع حال الإنسان بعد سنة، و`city` تتوقع حال مدينة من أجزائها.

الذاكرة تدخل في التخيل نفسه: ظروف المستقبل تُركَّب من ظروف السنوات المتذكَّرة، و«ماذا لو» يعيد
السنة كما كانت بظروفها وحظها ويغيّر القرار وحده. كل القيم بين 0 و1.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from nafs import WEIGHTS, Net

LIFE = ("صحة", "مال", "علاقات", "مهارة", "رضا")
DECISION = ("تعلّم", "عمل", "تواصل", "عناية بالنفس", "مخاطرة")
AROUND = ("اقتصاد", "سند", "مرض")
PARTS = ("سكان", "أبراج", "حدائق", "نقل عام", "بحر", "جبال")
CITY = ("ازدحام", "حرارة", "ضجيج", "جمال المنظر", "سهولة المشي")
NETS = ("year", "city")
S, D = len(LIFE), len(LIFE) + len(DECISION)  # الذكرى: [حال قبل :S، قرار S:D، ظروف D:]


def unit(name: str, value, shape: tuple[int | None, ...], forgotten: bool = False) -> np.ndarray:
    """مصفوفة بالشكل المطلوب وقيمها بين 0 و1. و`forgotten` يسمح بـNaN لتفصيل منسي."""
    a = np.asarray(value, np.float32)
    if a.ndim != len(shape) or any(want not in (None, got) for want, got in zip(shape, a.shape, strict=True)):
        raise ValueError(f"{name}: الشكل المطلوب {shape}، والشكل {a.shape}")
    if not ((a >= 0) & (a <= 1) | (forgotten & np.isnan(a))).all():
        raise ValueError(f"{name}: كل قيمة يجب أن تكون بين 0 و1")
    return a


class Hippocampus:
    """ذاكرة شخص واحد وتخيّله."""

    def __init__(self, path: Path = WEIGHTS / "hippocampus.npz") -> None:
        with np.load(path, allow_pickle=False) as f:
            self.nets = {
                n: Net({k.removeprefix(f"{n}_"): f[k] for k in f.files if k.startswith(f"{n}_")})
                for n in NETS
            }
        self.before = np.empty((0, D + len(AROUND)), np.float32)  # (الذكريات، حال + قرار + ظروف)
        self.after = np.empty((0, S), np.float32)  # (الذكريات، الحال بعد سنة)

    def _year(self, x: np.ndarray) -> np.ndarray:
        return np.clip(self.nets["year"].predict(x), 0, 1)  # (N, D + 3) ← (N, S)

    def _luck(self, before: np.ndarray, after: np.ndarray) -> np.ndarray:
        """ما حدث فعلًا في كل سنة ولم تتوقعه الشبكة: (N, S)."""
        return after - self._year(before)

    # ————— الذاكرة —————

    def remember(self, state, decision, around, after) -> int:
        """يحفظ سنة عاشها من مرة واحدة، ويعيد رقمها."""
        row = np.concatenate(
            [
                unit("الحال", state, (S,)),
                unit("القرار", decision, (len(DECISION),)),
                unit("الظروف", around, (len(AROUND),)),
            ]
        )
        after = unit("الحال بعدها", after, (S,))
        self.before, self.after = np.vstack([self.before, row]), np.vstack([self.after, after])
        return len(self.before) - 1

    def recall(self, cue) -> int:
        """رقم أقرب ذكرى إلى تفاصيل ناقصة. التفصيل المنسي NaN.

        المسافة على التفاصيل المعروفة وحدها، لا التشابه الجيبي كما في زبير: مفاتيح زبير اتجاهات معانٍ،
        وهنا مقادير يضيّعها توحيد الطول. قِيس على 1000 ذكرى: 98% للمسافة و94% للجيبي.
        """
        cue = unit("التلميح", cue, (self.before.shape[1],), forgotten=True)
        known = ~np.isnan(cue)
        if not len(self.before) or not known.any():
            raise ValueError("لا ذكرى محفوظة، أو لا تفصيل معروفًا في التلميح")
        return int(((self.before[:, known] - cue[known]) ** 2).sum(1).argmin())

    # ————— التخيل —————

    def imagine(self, state, plan, futures: int = 30, seed: int = 0) -> np.ndarray:
        """مستقبلات ممكنة لو عاش هذه الخطة: (futures، السنوات، الحال). plan قرار لكل سنة: (السنوات، 5).

        كل سنة قادمة تستعير ظروفها وحظها من سنة متذكَّرة تُسحب عشوائيًا. ومن لا ذاكرة له يتخيل بظروف
        الناس المعتادة، وبلا حظ. ويُطرح متوسط الحظ: ذكريات قليلة لا تثبت أن صاحبها محظوظ أو منحوس.
        """
        state, plan = unit("الحال", state, (S,)), unit("الخطة", plan, (None, len(DECISION)))
        if len(self.before):
            around, luck = self.before[:, D:], self._luck(self.before, self.after)
            luck = luck - luck.mean(0)
        else:
            around, luck = self.nets["year"].x_mean[None, D:], np.zeros((1, S), np.float32)
        picks = np.random.default_rng(seed).integers(0, len(around), (len(plan), futures))
        now, path = np.tile(state, (futures, 1)), []
        for decision, pick in zip(plan, picks, strict=True):
            now = self._year(np.hstack([now, np.tile(decision, (futures, 1)), around[pick]])) + luck[pick]
            now = np.clip(now, 0, 1)
            path.append(now)
        return np.stack(path, 1)

    def decide(self, state, plans: Sequence, seed: int = 0) -> int:
        """رقم الخطة التي يتخيل نهايتها أرضى. كل الخطط تُتخيَّل في الظروف نفسها، فالفرق من القرار وحده."""
        ends = [self.imagine(state, plan, seed=seed)[:, -1, LIFE.index("رضا")].mean() for plan in plans]
        return int(np.argmax(ends))

    def what_if(self, when: int, decision) -> np.ndarray:
        """ما كان سيحدث لو اختار `decision` في السنة `when`: الحال في كل سنة من بعدها حتى آخر ذكرى."""
        decision = unit("القرار", decision, (len(DECISION),))
        if not 0 <= when < len(self.before):
            raise ValueError(f"لا ذكرى برقم {when}، والمحفوظ {len(self.before)}")
        lived, after = self.before[when:], self.after[when:]
        if not np.allclose(lived[1:, :S], after[:-1], atol=1e-6):
            raise ValueError("الذكريات بعد هذه السنة غير متصلة: كل سنة يجب أن تبدأ من حيث انتهت التي قبلها")
        luck = self._luck(lived, after)  # يبقى كما كان
        now, path = lived[0, :S], []
        for i, year in enumerate(lived):
            chosen = decision if i == 0 else year[S:D]
            now = np.clip(self._year(np.concatenate([now, chosen, year[D:]])[None])[0] + luck[i], 0, 1)
            path.append(now)
        return np.stack(path)

    def imagine_city(self, parts) -> np.ndarray:
        """حال مدينة لم تُبنَ من أجزائها (PARTS)، بترتيب CITY."""
        return np.clip(self.nets["city"].predict(unit("الأجزاء", parts, (len(PARTS),))[None])[0], 0, 1)
