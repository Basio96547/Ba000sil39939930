"""يمتحن المشاعر (feelings.py): هل تتبع حال الجسد فعلًا؟ يحتاج نسخة محلية من مستودع زبير.

    python exam_feelings.py ../zubair      نحو دقيقتين، ويكتب weights/feelings.md

المخ الواحد لا يُغمى عليه تقريبًا، فلا شيء يُخاف منه. لذلك يُمتحن على جسد تعطّلت قشرته الجبهية: يعيش، ويجوع، ويقع.
والمقارنة بمشاعر جسد آخر في اللحظة نفسها: إن كانت تصيب مثلها فهي لا تتبع حاله هو.
"""

from __future__ import annotations

import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import train_motor as tm
from mind import Mind
from nafs import EMOTIONS, WEIGHTS
from train_awareness import auroc
from train_workspace import straight

MAPS, TICKS, SOON = range(130_000, 130_096), 3000, 50


def life(maps) -> tuple[np.ndarray, ...]:
    """المشاعر (T, N, 5)، وD (T, N)، وهل أُغمي عليه (T, N)."""
    from zubair.world import World

    worlds, mind = [World(seed=s) for s in maps], Mind.load(len(maps))
    now, mood, off, fell = tm.discomfort(worlds), [], [], []
    for _ in range(TICKS):
        act, before = straight(mind, tm.sense(worlds)), tm.faints(worlds)
        for w, a in zip(worlds, act, strict=True):
            w.step(int(a))
        then, now = now, tm.discomfort(worlds)
        fell.append(tm.faints(worlds) > before)
        mind.feel(np.where(fell[-1][:, None], 0, then - now) * 10, fell[-1])
        mood.append(mind.feelings.state)
        off.append(now.sum(1))
    return np.array(mood), np.array(off), np.array(fell)


def report(mood: np.ndarray, off: np.ndarray, fell: np.ndarray) -> str:
    last = TICKS - SOON
    soon = np.array([fell[t + 1 : t + SOON + 1].any(0) for t in range(last)])
    mine, now = mood[:last], off[:last]
    other = np.roll(mine, 1, 1)  # مشاعر الجسد المجاور

    def cells(i: int) -> str:
        own, theirs = (auroc(v[..., i].ravel(), soon.ravel()) for v in (mine, other))
        with_d, with_theirs = (np.corrcoef(v[..., i].ravel(), now.ravel())[0, 1] for v in (mine, other))
        return f"| {EMOTIONS[i]} | **{own:.2f}** | {theirs:.2f} | **{with_d:+.2f}** | {with_theirs:+.2f} |"

    return (
        "\n".join(
            [
                "# هل تتبع المشاعر حال الجسد؟",
                "",
                f"{len(MAPS)} جسدًا تعطّلت قشرته الجبهية، {TICKS} نبضة لكل منها، و{int(fell.sum())} إغماء.",
                f"التنبيه: احتمال أن يكون الشعور أعلى في لحظة يعقبها إغماء خلال {SOON} نبضة منه في غيرها.",
                "0.50 صدفة، وما دونها أن الشعور أقل قبل الإغماء. و«جسد آخر» مشاعر غيره في اللحظة نفسها.",
                "",
                "| الشعور | التنبيه قبل الإغماء | لجسد آخر | الارتباط بـD الآن | لجسد آخر |",
                "|---|---|---|---|---|",
                *(cells(i) for i in range(len(EMOTIONS))),
                "",
                "الخوف تصله إشارة النهاية من الوعي مباشرة، فتنبيهه قبل الإغماء متوقع من الوصل، لا اكتشاف.",
            ]
        )
        + "\n"
    )


def main() -> None:
    if len(sys.argv) != 2 or not (Path(sys.argv[1]) / "zubair" / "world").is_dir():
        raise SystemExit("الاستعمال: python exam_feelings.py <مجلد مستودع زبير>")
    sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
    with Pool(4) as pool:
        parts = pool.map(life, [MAPS[i::8] for i in range(8)], 1)
    text = report(*(np.concatenate(v, 1) for v in zip(*parts, strict=True)))
    (WEIGHTS / "feelings.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
