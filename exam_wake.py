"""هل يبقى ما تعلّمه بعد إطفائه؟ يحتاج نسخة محلية من مستودع زبير.

    python exam_wake.py ../zubair      نحو أربع دقائق، ويكتب weights/wake.md

يعيش الجسد ألف نبضة في عالمه، ثم سبعة آلاف في عالم انقلب طعامه، ثم يُحفظ في ملف npz ويُطفأ. يستيقظ من الملف على خريطة
جديدة طعامها منقلب، وتعلّمه مغلق حتى لا يُحسب له إلا ما في الملف. وبجانبه مخ وُلد للتو على الخريطة نفسها، وتعلّمه مغلق
أيضًا.

الشرط المودع قبل الامتحان: مجال 95% لفرق D (المستيقظ ناقص المولود) كله تحت الصفر.
"""

from __future__ import annotations

import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import train_motor as tm
from exam_plastic import FLIPPED
from nafs import WEIGHTS
from plastic import PlasticMind

MAPS, NEW = range(160_000, 160_032), 1000  # والخريطة الجديدة لكل جسد: رقمه الأول + NEW
BEFORE, FLIPPED_FOR, AFTER = 1000, 7000, 2000


def live(minds: list[PlasticMind], worlds: list, ticks: int) -> tuple[np.ndarray, np.ndarray]:
    """مخ واحد لكل الأجساد، أو مخ لكل جسد ← D (N,)، وكم أُغمي عليه (N,)."""
    each = np.array_split(np.arange(len(worlds)), len(minds))
    d, now, start = np.zeros(len(worlds)), tm.discomfort(worlds), tm.faints(worlds)
    for _ in range(ticks):
        senses, faints = tm.sense(worlds), tm.faints(worlds)
        act = np.concatenate([m.decide(senses[i]) for m, i in zip(minds, each, strict=True)])
        for w, a in zip(worlds, act, strict=True):
            w.step(int(a))
        then, now = now, tm.discomfort(worlds)
        fell = tm.faints(worlds) > faints
        relief = np.where(fell[:, None], 0, then - now) * 10
        for m, i in zip(minds, each, strict=True):
            m.feel(relief[i], fell[i])
        d += now.sum(1) / ticks
    return d, tm.faints(worlds) - start


def life(maps: range) -> list[np.ndarray]:
    from zubair.world import World

    mind, worlds = PlasticMind.load(len(maps)), [World(seed=s) for s in maps]
    live([mind], worlds, BEFORE)
    for w in worlds:
        w.cfg.update(FLIPPED)
    live([mind], worlds, FLIPPED_FOR)
    woke, born = [], [PlasticMind.load(1) for _ in maps]
    with tempfile.TemporaryDirectory() as folder:
        for i in range(len(maps)):
            mind.save(Path(folder) / f"{i}.npz", i)
            woke.append(PlasticMind.wake(Path(folder) / f"{i}.npz"))
            woke[-1].reborn(0)  # الخريطة جديدة، فخريطة القديم لا تنفعه
    out = []
    for minds in (woke, born):
        for m in minds:
            m.rate = 0
        worlds = [World(seed=s + NEW) for s in maps]
        for w in worlds:
            w.cfg.update(FLIPPED)
        out += live(minds, worlds, AFTER)
    return out


def main() -> None:
    if len(sys.argv) != 2 or not (Path(sys.argv[1]) / "zubair" / "world").is_dir():
        raise SystemExit("الاستعمال: python exam_wake.py <مجلد مستودع زبير>")
    sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
    with Pool(4) as pool:
        woke, fell, born, fell_born = map(
            np.concatenate, zip(*pool.map(life, [MAPS[i::4] for i in range(4)]), strict=True)
        )
    low, high = tm.spread(woke - born)
    text = f"""# هل يبقى ما تعلّمه بعد إطفائه؟

{len(MAPS)} جسدًا. تعلّم كل منها {FLIPPED_FOR} نبضة في عالم انقلب طعامه، ثم حُفظ وأُطفئ، ثم استيقظ على خريطة جديدة طعامها
منقلب وعاش {AFTER} نبضة وتعلّمه مغلق. D بُعد الجسد عن توازنه، والأقل أفضل.

| | D | إغماء |
|---|---|---|
| استيقظ من ملفه | **{woke.mean():.2f}** | {fell.mean():.2f} |
| وُلد للتو | {born.mean():.2f} | {fell_born.mean():.2f} |

الشرط المودع: الفرق كله تحت الصفر. والفرق من {low:+.2f} إلى {high:+.2f}. {"تحقق" if high < 0 else "**لم يتحقق**"}.
"""
    (WEIGHTS / "wake.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
