"""يعلّم الجسد أسماء الأشياء من السماع، ثم يمتحن كلامه. يحتاج نسخة محلية من مستودع زبير.

    python train_voice.py ../zubair      نحو دقيقتين. يحفظ weights/voice.npz ويكتب weights/voice.md

كيف يتعلم الطفل هنا: يعيش الجسد في عالمه بمخه الواحد، ومن بجانبه يقول أحيانًا كلمة واحدة عن شيء يراه الجسد أو عن
فعله. ولا يشير إلى ما يقصد، وكلمة من كل خمس لا علاقة لها بما حوله. فالمعنى لا يُعرف من مرة، بل من مرات كثيرة تختلف
فيها الأشياء وتبقى الكلمة.

ما يقوله من بجانبه (`SAYS`) هو معرفته هو بالعربية، ولا يدخل المخ: يصله نص الكلمة وما تحسّه حواسه لحظتها فقط.
"""

from __future__ import annotations

import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import train_motor as tm
import workspace as ws
from awareness import ACTIONS
from mind import Mind
from motor import KIND_OF, KINDS
from nafs import WEIGHTS
from sentence import Speaker
from voice import SEEN, SENSED, THINGS, VOCABULARY, Voice, Words, scene

SAYS = dict(zip(SEEN, THINGS, strict=True)) | {
    "راحة": "جَلَسَ", "مشي": "ذَهَبَ", "أكل": "أَكَلَ", "شرب": "شَرِبَ", "نوم": "نَامَ", "لمس": "لَمَسَ"
}  # fmt: skip
INTENT, BLIND = "مستقبل", "مستقبل بلا مساحة عمل"
SOON = 60  # نبضات: ما لم يبلغه خلالها يُعدّ خبرًا لم يصدق
SCHOOL, EXAM = range(90_000, 90_064), range(92_000, 92_048)
TICKS, TALK, STRAY = 1500, 0.2, 0.2


def listen(maps) -> tuple[np.ndarray, np.ndarray]:
    """ما أحسّه لحظة كل كلمة سمعها، والكلمة."""
    from zubair.world import World

    rng, worlds, mind = np.random.default_rng(maps[0]), [World(seed=s) for s in maps], Mind.load(len(maps))
    felt, heard = [], []
    for _ in range(TICKS):
        act = mind.decide(tm.sense(worlds))
        act = np.where(rng.random(len(act)) < 0.15, rng.integers(0, len(ACTIONS), len(act)), act)
        for w, a in zip(worlds, act, strict=True):
            w.step(int(a))
        after = tm.sense(worlds)
        near = scene(after, act)
        for b in np.flatnonzero(rng.random(len(maps)) < TALK):
            if worlds[b].collapsed:
                continue
            clear = near[b, : len(SEEN)]
            # نصف الكلام عن الفعل ونصفه عن الأشياء، والأقرب إلى الجسد يُذكر أكثر. ومن خمس كلمات واحدة شاردة
            word = SAYS[KINDS[KIND_OF[act[b]]]]
            if clear.any() and rng.random() < 0.5:
                word = SAYS[SEEN[rng.choice(len(SEEN), p=clear / clear.sum())]]
            if rng.random() < STRAY:
                word = VOCABULARY[rng.integers(len(VOCABULARY))]
            felt.append(near[b])
            heard.append(VOCABULARY.index(word))
    return np.array(felt), np.array(heard)


def grads(
    w: np.ndarray, b: np.ndarray, x: np.ndarray, y: np.ndarray, decay: float
) -> tuple[float, np.ndarray, np.ndarray]:
    """-log لاحتمال الكلمة المسموعة، وتدرّجه."""
    p = Words(w, b).guess(x)
    rows = np.arange(len(x))
    loss = -np.log(p[rows, y] + 1e-12).mean() + decay * (w**2).sum()
    d = p.copy()
    d[rows, y] -= 1
    return float(loss), x.T @ d / len(x) + 2 * decay * w, d.mean(0)


def study(x: np.ndarray, y: np.ndarray, steps: int = 6000, rate: float = 2.0, decay: float = 1e-5) -> Words:
    w, b = np.zeros((len(SENSED), len(VOCABULARY)), np.float32), np.zeros(len(VOCABULARY), np.float32)
    for _ in range(steps):
        _, gw, gb = grads(w, b, x, y, decay)
        w, b = w - rate * gw, b - rate * gb
    return Words(w, b)


def speak(job: tuple) -> list[tuple]:
    """يعيش ويتكلم على خرائط لم يتعلم عليها. لكل جملة: الزمن، ونصها، وهل صدقت، ومن أي مصدر."""
    from zubair.world import World

    maps, words = job
    speaker, out = Speaker.load(), []
    for seed in maps:
        rng, world, mind = np.random.default_rng(seed), World(seed=seed), Mind.load(1)
        voice, senses = Voice(mind, words, speaker), tm.sense([world])
        waiting, last_goal, real = [], None, []
        for t in range(TICKS):
            act = int(mind.decide(senses)[0])
            goal = tuple(mind.goal[0])
            if goal != last_goal:
                said = voice.intend()
                if said:
                    waiting.append((t, goal, said, INTENT))
                    # وفي اللحظة نفسها: لو لم يصله الفائز، فسمّى مكانًا يتذكره بالحظ
                    known = np.argwhere(mind.places.what[0][..., ws.WORTH_RECALL].any(-1))[:, ::-1] - ws.REACH
                    luck = known[rng.integers(len(known))]
                    said = voice.intend(luck)
                    if said:
                        waiting.append((t, tuple(luck), said, BLIND))
                last_goal = goal
            if rng.random() < tm.SLIP:
                act = int(rng.integers(len(ACTIONS)))
            before = dict(world.stats)
            world.step(act)
            senses = tm.sense([world])
            gained = [k for k in ("eats_red", "eats_purple", "drinks") if world.stats[k] > before[k]]
            did = gained[0] if gained else "sleep" if world.asleep and not world.collapsed else None
            event = voice.notice(senses[0], act)
            if event and rng.random() < 0.2:
                said = voice.now(event)
                if said:
                    out.append(("حاضر", said.sentence.text, _true(said, did)))
            if did:
                real.append(did)
            elif real and rng.random() < 0.01:
                said = voice.remember()
                if said:
                    out.append(("ماضٍ", said.sentence.text, _true(said, real[-1])))
            home = [int(v.min()) for v in np.nonzero(world.terrain == 4)][::-1]
            here = np.array(world.pos) - home
            for item in list(waiting):
                since, cell, said, kind = item
                near = np.abs(here - cell).sum() <= 1
                if near or t - since > SOON:
                    out.append((kind, said.sentence.text, near and _there(world, cell, home, said)))
                    waiting.remove(item)
    return out


FACT = {"eats_red": ("أَكَلَ", "تُفَّاحَة"), "eats_purple": ("أَكَلَ", "تُوتَة"), "drinks": ("شَرِبَ", "مَاء"), "sleep": ("نَامَ", None)}


def _true(said, did: str | None) -> bool:
    """هل قال ما وقع فعلًا في العالم؟"""
    if did is None:
        return False
    verb, thing = FACT[did]
    return said.verb == verb and (None if said.thing is None else SAYS[SEEN[said.thing]]) == thing


def _there(world, cell, home, said) -> bool:
    x, y = cell[0] + home[0], cell[1] + home[1]
    kind, bush = int(world.terrain[y, x]), int(world.bush[y, x])
    real = {2: "ماء", 3: "شوك", 4: "بيت"}.get(kind)
    options = {real} | ({"شجيرة", ("ثمرة حمراء", "ثمرة بنفسجية")[bush - 1]} if bush else set())
    options |= {"شيء جديد"} if any((o["x"], o["y"]) == (x, y) for o in world.novel) else set()
    return SEEN[said.thing] in options


def main() -> None:
    if len(sys.argv) != 2 or not (Path(sys.argv[1]) / "zubair" / "world").is_dir():
        raise SystemExit("الاستعمال: python train_voice.py <مجلد مستودع زبير>")
    sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
    with Pool(4) as pool:
        parts = pool.map(listen, [SCHOOL[i::4] for i in range(4)], 1)
        x, y = (np.concatenate(v) for v in zip(*parts, strict=True))
        words = study(x, y)
        names = {s: words.name(i) for i, s in enumerate(SENSED)}
        print(len(y), "كلمة سمعها", names)
        tm.save(WEIGHTS / "voice.npz", w=words.w, b=words.b)
        said = sum(pool.map(speak, [(EXAM[i::12], words) for i in range(12)], 1), [])
    text = report(len(y), words, said)
    (WEIGHTS / "voice.md").write_text(text, encoding="utf-8")
    print(text)


def report(heard: int, words: Words, said: list[tuple]) -> str:
    names = [(s, words.name(i), SAYS[s.removeprefix("فعل: ")]) for i, s in enumerate(SENSED)]
    right = sum(got == want for _, got, want in names)
    lines = [
        "# ماذا يقول الجسد عن نفسه؟",
        "",
        f"سمع {heard} كلمة، وواحدة من كل خمس لا علاقة لها بما حوله. تعلّم {right} اسمًا صحيحًا من {len(names)}:",
        "",
        *(f"- {s}: {got or 'لم يتعلم له اسمًا'}{'' if got in (None, want) else ' (خطأ)'}" for s, got, want in names),
        "",
        f"ثم عاش على {len(EXAM)} خريطة جديدة وتكلم. الصدق يُحسب من العالم، لا من مخه: هل وقع ما قاله؟ وللمستقبل: هل بلغ",
        f"المكان خلال {SOON} نبضة، وكان فيه ما سمّاه؟",
        "",
        "| عمّ يتكلم | الجمل | الصادق | مثال |",
        "|---|---|---|---|",
    ]
    for kind in (INTENT, BLIND, "حاضر", "ماضٍ"):
        mine = [s for s in said if s[0] == kind]
        texts, count = np.unique([s[1] for s in mine], return_counts=True)
        shown = "، ".join(f"{texts[i]} ({count[i]})" for i in np.argsort(-count)[:4])
        lines.append(f"| {kind} | {len(mine)} | **{np.mean([s[2] for s in mine]):.1%}** | {shown} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
