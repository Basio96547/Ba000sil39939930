"""يمتحن التعلّم المستمر (plastic.py) في عالم ينقلب فيه الطعام. يحتاج نسخة محلية من مستودع زبير.

    python exam_plastic.py ../zubair      نحو ست دقائق، ويكتب weights/plastic.md

يعيش الجسد في العالم الذي تعلّم فيه، ثم تتبدل الثمار ولا يخبره أحد: الحمراء لا تعود تُشبع، والبنفسجية تُشبع ولا تُسمّم.
ثم يعود العالم كما كان. المخ نفسه مرتين، مرة بأوزان ثابتة ومرة بأوزان تتعلم، ومرتين أخريين في عالم لا يتغير.

الشرطان المودعان قبل الامتحان، ومجال 95% كله في جهة الشرط:
1) بعد الانقلاب يعيش المتعلم أفضل من الثابت.
2) في عالم لا يتغير لا يضرّه التعلّم: الفرق في D دون 0.01.
"""

from __future__ import annotations

import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import train_motor as tm
from nafs import PARAMS, WEIGHTS
from plastic import RATE, PlasticMind

FLIPPED = {"eat_red_energy": 0.0, "eat_purple_energy": 0.30, "poison_nausea": 0.0}
MAPS, TICKS, FLIP, BACK, STEP = range(150_000, 150_032), 12_000, 2000, 9000, 1000


def life(job: tuple) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """D لكل ألف نبضة (T, N)، وما أكل من كل لون وكم أُغمي عليه (T, N, 3)، وكم انفتح التعلّم (T, N)."""
    from zubair.world import World

    maps, rate, flips = job
    p = tm.load(WEIGHTS / "workspace.npz")
    worlds, was = [World(seed=s) for s in maps], None
    mind = PlasticMind({k: p[k] for k in (*PARAMS, "x_mean", "x_std")}, len(maps), maps[0], rate)
    now, n = tm.discomfort(worlds), TICKS // STEP
    d, open_, ate = np.zeros((n, len(maps))), np.zeros((n, len(maps))), np.zeros((n, len(maps), 3))
    for t in range(TICKS):
        if flips and t == FLIP:
            was = [{k: w.cfg[k] for k in FLIPPED} for w in worlds]
            for w in worlds:
                w.cfg.update(FLIPPED)
        if flips and t == BACK:
            for w, cfg in zip(worlds, was, strict=True):
                w.cfg.update(cfg)
        act, faints = mind.decide(tm.sense(worlds)), tm.faints(worlds)
        for w, a in zip(worlds, act, strict=True):
            w.step(int(a))
        then, now = now, tm.discomfort(worlds)
        fell = tm.faints(worlds) > faints
        mind.feel(np.where(fell[:, None], 0, then - now) * 10, fell)
        d[t // STEP] += now.sum(1) / STEP
        open_[t // STEP] += mind.openness / STEP
        ate[t // STEP] = [[w.stats[k] for k in ("eats_red", "eats_purple", "faints")] for w in worlds]
    return d, np.diff(ate, axis=0, prepend=0), open_


def report(got: dict[tuple[bool, bool], tuple[np.ndarray, ...]]) -> str:
    def line(name: str, values: np.ndarray, form: str) -> str:
        return f"| {name} | " + " | ".join(format(v, form) for v in values.mean(1)) + " |"

    d = {k: v[0] for k, v in got.items()}
    flipped = slice(FLIP // STEP, BACK // STEP)
    first = tm.spread((d[True, True] - d[False, True])[flipped].mean(0))
    second = tm.spread((d[True, False] - d[False, False]).mean(0))
    verdict = lambda ok: "تحقق" if ok else "**لم يتحقق**"
    learned, frozen = got[True, True], got[False, True]
    return (
        "\n".join(
            [
                "# التعلّم المستمر في عالم ينقلب",
                "",
                f"{len(MAPS)} جسدًا على خرائط جديدة، {TICKS} نبضة لكل. ينقلب الطعام بعد {FLIP} نبضة، ويعود بعد {BACK}.",
                "كل عمود ألف نبضة، نحو أربعة أيام. D بُعد الجسد عن توازنه، والأقل أفضل.",
                "",
                "| | " + " | ".join(str(i + 1) for i in range(TICKS // STEP)) + " |",
                "|---" * (TICKS // STEP + 1) + "|",
                line("D: يتعلم، والعالم ينقلب", d[True, True], ".2f"),
                line("D: ثابت، والعالم ينقلب", d[False, True], ".2f"),
                line("D: يتعلم، والعالم لا يتغير", d[True, False], ".3f"),
                line("D: ثابت، والعالم لا يتغير", d[False, False], ".3f"),
                line("المتعلم: ثمار حمراء", learned[1][..., 0], ".1f"),
                line("المتعلم: ثمار بنفسجية", learned[1][..., 1], ".1f"),
                line("الثابت: ثمار بنفسجية", frozen[1][..., 1], ".1f"),
                line("إغماء: المتعلم", learned[1][..., 2], ".2f"),
                line("إغماء: الثابت", frozen[1][..., 2], ".2f"),
                line("كم انفتح التعلّم", learned[2], ".0%"),
                "",
                "## الشرطان المودعان قبل الامتحان",
                "",
                f"1. بعد الانقلاب يعيش المتعلم أفضل: من {first[0]:+.2f} إلى {first[1]:+.2f}. {verdict(first[1] < 0)}.",
                f"2. في عالم لا يتغير لا يضرّه التعلّم: الفرق من {second[0]:+.4f} إلى {second[1]:+.4f}."
                f" {verdict(second[1] < 0.01)}.",
            ]
        )
        + "\n"
    )


def main() -> None:
    if len(sys.argv) != 2 or not (Path(sys.argv[1]) / "zubair" / "world").is_dir():
        raise SystemExit("الاستعمال: python exam_plastic.py <مجلد مستودع زبير>")
    sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
    kinds = [(learns, flips) for learns in (True, False) for flips in (True, False)]
    with Pool(4) as pool:
        parts = pool.map(life, [(MAPS[i::4], RATE * learns, flips) for learns, flips in kinds for i in range(4)], 1)
    got = {
        kind: tuple(np.concatenate(v, 1) for v in zip(*parts[4 * j : 4 * j + 4], strict=True))
        for j, kind in enumerate(kinds)
    }
    text = report(got)
    (WEIGHTS / "plastic.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
