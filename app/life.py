"""ما يشغّله التطبيق: المخ نفسه في العالم نفسه، نبضة بعد نبضة. لا مشهد مسجَّل ولا رد مكتوب.

    Life     حياة واحدة متصلة: تُعاش وتُعرض وتُحفظ وتُستأنف
    exam     أربعة يحرّكون الجسد نفسه على الخرائط نفسها
    lab      حياة قصيرة تُعاد في أي مكان، وتُقارن بما خرج في المختبر
    hear     كلمة مكتوبة ← قراءتها ومعناها، وما يعرفه منها هذا الجسد
    person   نفس إنسان: أحداث وساعات ← مشاعر
    future   الحُصين يتخيل عشر سنوات بقرارين
    App      ما تناديه الصفحة. والمحادثة في `talk.py`

كل رقم يخرج من هنا محسوب لحظتها من المخ أو من العالم. وما يصل الصفحة JSON.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from zubair.tools.world_probe import make_reflex
from zubair.world import World, body_deviations
from zubair.world.world import SHELTER

import train_motor as tm
import train_voice as tv
import workspace as ws
from awareness import ACTIONS, NEEDS, softmax
from exam_plastic import FLIPPED
from hippocampus import DECISION, LIFE, Hippocampus
from language import CONCEPTS, Language
from mind import NOWHERE, Mind
from motor import KINDS, Motor
from nafs import EMOTIONS, PARAMS, Event, Nafs, Person
from plastic import PlasticMind
from read import Ear, fold
from sentence import Speaker
from voice import SEEN, SENSED, VOCABULARY, Voice, Words

DAY = 240  # نبضات اليوم في عالم زبير
SHOWN = 5  # كم اقتراحًا يُعرض من المتنافسين
GAINS = {"eats_red": "أكل ثمرة حمراء", "eats_purple": "أكل ثمرة بنفسجية", "drinks": "شرب"}
# رموز الخانات على الخريطة
BLANK, GROUND, WALL, WATER, THORN, HOME, BUSH, RED, PURPLE, UNSURE, NOVEL = range(11)
MADE_OF = np.array([GROUND, WALL, WATER, THORN, HOME])  # رقم الأرض في عالم زبير ← رمزها هنا
SLEEP = ACTIONS.index("نوم")


class Watched(PlasticMind):
    """المخ المتعلم نفسه، ومعه نسخة مما تنافس فيه ليراها الناظر. لا يغيّر قرارًا."""

    contest = None

    def ignite(self, m, winner: np.ndarray) -> None:
        self.contest = (m, self.score(m)[0], int(winner[0]))
        super().ignite(m, winner)


class Life:
    def __init__(self, seed: int, world: World | None = None, mind: Watched | None = None) -> None:
        self.words, self.speaker = Words.load(), Speaker.load()
        self.mind = mind or Watched.load(1)
        self.flipped, self.days, self.today = False, [], [0.0, 0, 0.0]  # [مجموع D، نبضات، انفتاح التعلّم]
        self.told = {t: [0, 0] for t in ("مستقبل", "حاضر", "ماضٍ")}  # [صدق، قال]
        self.mine = {"أنا": [0, 0], "غيري": [0, 0]}  # [أصاب، سُئل]
        self._settle(world or World(seed=seed))

    def _settle(self, world: World) -> None:
        """يبدأ في عالم: لا شيء معلّق من عالم قبله."""
        self.world, self.voice = world, Voice(self.mind, self.words, self.speaker)
        self.home = [int(v.min()) for v in np.nonzero(world.terrain == SHELTER)][::-1]  # (x, y)
        self.senses, self.off = tm.sense([world]), tm.discomfort([world])
        self.goal, self.waiting, self.log = tuple(NOWHERE), [], []
        self.push, self.pushed, self.last, self.did, self.act = None, None, None, None, 0
        self.truly: list[int] = []  # أنواع الأفعال التي وقعت في العالم فعلًا على هذه الخريطة، ليُقابَل بها ما يقوله

    def move(self, seed: int, fresh: bool) -> None:
        """خريطة جديدة. fresh: ومخ وُلد للتو، وإلا بقي ما تعلّمه ونسي المكان وحده."""
        if fresh:
            self.__init__(seed)
            return
        self.mind.reborn(0)
        world = World(seed=seed)
        world.cfg.update(FLIPPED if self.flipped else {})
        self._settle(world)

    def flip(self, on: bool) -> None:
        """ينقلب الطعام: الأحمر لا يُشبع، والبنفسجي يُشبع ولا يُسمّم. ولا يُقال للمخ شيء."""
        born = World(seed=0).cfg
        self.world.cfg.update(FLIPPED if on else {k: born[k] for k in FLIPPED})
        self.flipped = on

    # ————— النبضة —————

    def beat(self) -> int:
        """يحسّ ← يقرر ← يفعل ← يرتاح أو يتعب. ويعيد ما وقع فعلًا من ACTIONS."""
        w, mind, before, stats = self.world, self.mind, self.senses, dict(self.world.stats)
        want = int(mind.decide(before)[0])
        self._intend()
        done, forced = want if self.push is None else self.push, w.collapsed
        w.step(done)
        self.senses = tm.sense([w])
        was, self.off = self.off, tm.discomfort([w])
        fell = np.array([w.stats["faints"] > stats["faints"]])
        mind.feel(np.where(fell[:, None], 0, was - self.off) * 10, fell)
        gained = [k for k in GAINS if w.stats[k] > stats[k]]
        did = gained[0] if gained else "sleep" if w.asleep and not w.collapsed else None
        kind = KINDS.index({"drinks": "شرب", "sleep": "نوم"}.get(did, "أكل")) if did else None
        if did and kind not in self.truly:
            self.truly.append(kind)
        if not forced:  # من أُغمي عليه لا يختار، فلا يُسأل من الفاعل
            self._whose(before, want, done)
        self._tell(want, did)
        self.push, self.act = None, SLEEP if forced else done
        self._count()
        return done

    def _whose(self, before: np.ndarray, want: int, done: int) -> None:
        """أنا الفاعل أم غيري؟ يحكم مما أراده وما أحسّه، ولا يُقال له إنه دُفع."""
        net = self.mind.motor.mind
        me = float(softmax(net.feel("self", before, np.array([want]), self.senses))[0, 1])
        if done != want:
            self.mine["غيري"][0] += me < 0.5
            self.mine["غيري"][1] += 1
        elif self.push is None:
            self.mine["أنا"][0] += me >= 0.5
            self.mine["أنا"][1] += 1
        if self.push is not None:
            self.pushed = {"want": ACTIONS[want], "done": ACTIONS[done], "other": 1 - me, "at": self.world.tick}

    def _count(self) -> None:
        day = self.today
        day[0] += float(self.off.sum())
        day[1] += 1
        day[2] += float(self.mind.openness[0])
        if day[1] == DAY:
            self.days.append([day[0] / DAY, day[2] / DAY, self.flipped, self.world.stats["faints"]])
            self.today = [0.0, 0, 0.0]

    # ————— القول، وصدقه من العالم —————

    def _say(self, said, true: bool | None) -> dict:
        line = {"text": said.sentence.text, "tense": said.tense, "true": true, "at": self.world.tick}
        self.log = [*self.log[-19:], line]
        if true is not None:
            self._judge(said.tense, true)
        return line

    def _judge(self, tense: str, true: bool) -> None:
        self.told[tense][0] += bool(true)
        self.told[tense][1] += 1

    def _intend(self) -> None:
        goal = tuple(self.mind.goal[0])
        if goal != self.goal:
            self.goal, said = goal, self.voice.intend()
            if said:
                self.waiting.append((self.world.tick, goal, said, self._say(said, None)))

    def _tell(self, act: int, did: str | None) -> None:
        event = self.voice.notice(self.senses[0], act)
        if event and (event != self.last or event[1] is not None):  # النوم حدث واحد وإن طال
            said = self.voice.now(event)
            if said:
                self._say(said, tv._true(said, did))
        self.last, self.did = event, did or self.did
        here = np.array(self.world.pos) - self.home
        for item in list(self.waiting):
            since, cell, said, line = item
            near = np.abs(here - cell).sum() <= 1
            if near or self.world.tick - since > tv.SOON:
                line["true"] = bool(near and tv._there(self.world, cell, self.home, said))
                self._judge("مستقبل", line["true"])
                self.waiting.remove(item)

    def ask(self) -> None:
        """ماذا فعلتَ آخر مرة؟"""
        said = self.voice.remember()
        if said:
            self._say(said, tv._true(said, self.did))

    def real_cells(self, sensed: int) -> set[tuple[int, int]]:
        """أين هذا الشيء في العالم كما هو؟ والشجيرة مكان ثمرتها وإن قُطفت."""
        w, name = self.world, SEEN[sensed]
        if name == "شيء جديد":
            return {(int(o["x"]), int(o["y"])) for o in w.novel}
        grounds = {"جدار": WALL, "ماء": WATER, "شوك": THORN, "بيت": HOME}
        colours = {"شجيرة": (1, 2), "ثمرة حمراء": (1,), "ثمرة بنفسجية": (2,)}
        there = MADE_OF[w.terrain] == grounds[name] if name in grounds else np.isin(w.bush, colours[name])
        return {(int(x), int(y)) for y, x in np.argwhere(there)}

    # ————— ما يراه الناظر —————

    def _remembered(self) -> np.ndarray:
        """خريطته كما يتذكرها، على مقاس العالم. 0 لما لم يره قط."""
        spots, side = self.mind.places, np.arange(16) + ws.REACH
        at = np.ix_(side - self.home[1], side - self.home[0])
        what, colour = spots.what[0][at] > 0, spots.colour[0][at]
        out = np.where(spots.when[0][at] >= 0, GROUND, BLANK)
        for channel, code in ((ws.WALL, WALL), (ws.WATER, WATER), (ws.THORN, THORN), (ws.SHELTER, HOME)):
            out[what[..., channel]] = code
        red, purple = what[..., ws.RED], what[..., ws.PURPLE]
        out[what[..., ws.BUSH]] = BUSH
        out[red & ~purple], out[purple & ~red] = RED, PURPLE
        out[red & purple & ~colour.any(-1)] = UNSURE  # رآها في الظلام فلا يعرف لونها
        out[what[..., ws.NOVEL]] = NOVEL
        return out

    def _real(self) -> np.ndarray:
        w = self.world
        out = MADE_OF[w.terrain]
        ripe = w.bush_timer == 0
        for color, code in ((1, RED), (2, PURPLE)):
            out[w.bush == color] = BUSH
            out[(w.bush == color) & ripe] = code
        for o in w.novel:
            out[o["y"], o["x"]] = NOVEL
        return out

    def _path(self) -> list[list[int]]:
        """الطريق الذي رسمته القشرة الجبهية من مكانه إلى هدفه."""
        at, path = self.mind.here[0].copy(), []
        if self.goal == tuple(NOWHERE):
            return path
        for _ in range(40):
            if np.abs(self.mind.goal[0] - at).sum() == 0:
                break
            move, _ = self.mind.route.step(np.array([0]), at[None])
            at = at + {1: (0, -1), 2: (1, 0), 3: (0, 1), 4: (-1, 0)}[int(move[0])]
            path.append((at + self.home).tolist())
        return path

    def _offers(self) -> list[dict]:
        """ما تنافس في مساحة العمل آخر مرة، من الأعلى تقديرًا."""
        if self.mind.contest is None:
            return []
        m, score, winner = self.mind.contest
        out = []
        for row in np.argsort(-score)[:SHOWN]:
            if not m.there[0, row]:
                continue
            x, cell = m.offers[0, row], m.cell[0, row]
            inside = [n for n, v in zip(ws.OFFER["فيه"], x[ws.COL["فيه"]], strict=True) if v > 0]
            name = "عادته هنا" if row == 0 else (inside[-1] if inside else "مكان لم يره")
            far = 0 if row == 0 else int(np.abs(cell - self.mind.here[0]).sum())
            out.append({"name": name, "far": far, "worth": float(score[row]), "won": bool(row == winner)})
        return out

    def frame(self) -> dict:
        w, mind, now = self.world, self.mind, self.off
        nets = ((mind.motor.synapses.p, mind.motor.synapses.born), (mind.ideas.p, mind.ideas.born))
        moved = sum(float(np.abs(p[k] - b[k]).sum()) for p, b in nets for k in PARAMS)
        born = sum(float(np.abs(b[k]).sum()) for _, b in nets for k in PARAMS)
        return {
            "seed": w.seed,
            "tick": w.tick,
            "light": w.brightness(),
            "pos": list(w.pos),
            "act": ACTIONS[self.act],
            "asleep": w.asleep,
            "fainted": w.collapsed,
            "map": self._remembered().ravel().tolist(),
            "real": self._real().ravel().tolist(),
            "goal": None if self.goal == tuple(NOWHERE) else (np.array(self.goal) + self.home).tolist(),
            "path": self._path(),
            "offers": self._offers(),
            "needs": list(zip(NEEDS, body_deviations(w.body).values(), strict=True)),
            "d": float(now.sum()),
            "days": self.days[-60:],
            "lived": len(self.days) * DAY + self.today[1],
            "mean": (sum(v[0] for v in self.days) * DAY + self.today[0]) / max(1, len(self.days) * DAY + self.today[1]),
            "stats": {k: w.stats[k] for k in ("faints", *GAINS)},
            "feelings": list(zip(EMOTIONS, mind.feelings.state[0].tolist(), strict=True)),
            "open": float(mind.openness[0]),
            "changed": moved / born,
            "flipped": self.flipped,
            "log": self.log[-6:],
            "told": self.told,
            "mine": self.mine,
            "pushed": self.pushed,
        }

    # ————— الحفظ —————

    def save(self, folder: str) -> None:
        folder = Path(folder)
        self.mind.save(folder / "brain.npz")
        self.world.save(folder / "world.npz")
        keep = ("flipped", "days", "today", "told", "mine", "truly")
        notes = {k: getattr(self, k) for k in keep} | {"lived": list(self.voice.lived)}
        (folder / "notes.json").write_text(json.dumps(notes, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def wake(cls, folder: str) -> Life:
        folder = Path(folder)
        world = World.load(folder / "world.npz")
        life = cls(world.seed, world, Watched.wake(folder / "brain.npz"))
        notes = json.loads((folder / "notes.json").read_text(encoding="utf-8"))
        life.voice.lived.extend(tuple(e) for e in notes.pop("lived"))
        for k, v in notes.items():
            setattr(life, k, v)
        return life


# ————— الامتحان —————


def exam(seeds: list[int], ticks: int, tell=lambda *_: None) -> list[dict]:
    """من يحرّك الجسد أفضل؟ الشروط شروط الامتحان المنشور في weights/workspace.md، على خرائط يختارها الناظر.

    `tell` (الاسم، ما مضى من 0 إلى 1) يُنادى أثناء العيش.
    """
    n, rng = len(seeds), np.random.default_rng(seeds[0])
    motor, mind, reflexes = Motor.load(), Mind.load(n), [make_reflex(s) for s in seeds]
    bodies = {
        "أفعال عشوائية": (lambda _, s: rng.integers(0, len(ACTIONS), n), 0.0),
        "منعكس مكتوب باليد": (
            lambda worlds, _: np.array([r(w.observe()) for r, w in zip(reflexes, worlds, strict=True)]),
            0.0,
        ),
        "الحركة وحدها": (lambda _, s: motor.decide(s), tm.SLIP),
        "المخ الواحد": (lambda _, s: mind.decide(s), tm.SLIP),
    }
    out = []
    for name, (walk, slip) in bodies.items():
        beats = iter(range(ticks))

        def step(worlds, senses, walk=walk, name=name, beats=beats):
            t = next(beats)
            if t % 25 == 0:
                tell(name, t / ticks)
            return walk(worlds, senses)

        d, stats = tm.live(step, seeds, ticks, slip)
        total = {k: int(sum(s[k] for s in stats)) for k in ("faints", *GAINS)}
        out.append({"name": name, "d": float(d.mean()), "each": d.tolist(), **total})
        tell(name, 1.0)
    return out


def lab(seed: int, ticks: int, tell=lambda *_: None) -> dict:
    """حياة تُعاد كما هي: كل أفعالها، وكل ما قاله، وD."""
    life, acts = Life(seed), []
    for t in range(ticks):
        acts.append(life.beat())
        if t % 25 == 0:
            tell("", t / ticks)
    said = [f"{v['at']} {v['text']}" for v in life.log]
    return {"seed": seed, "ticks": ticks, "acts": "".join(map(str, acts)), "d": life.frame()["mean"], "said": said}


# ————— الكلمة والإنسان —————


def bare(word: str) -> str:
    """الكلمة بلا تشكيل، كما يكتبها الناس."""
    return fold("".join(c for c in word if not "\u064b" <= c <= "\u0652"))


def hear(ear: Ear, lobe: Language, text: str, life: Life) -> list[dict]:
    out, known = [], {bare(w): w for w in VOCABULARY}
    for word, found in ear.hear(text):
        best = found[0]
        item = {
            "word": word,
            "readings": [{"word": h.word, "kind": h.kind, "root": h.root, "sure": h.certainty} for h in found[:3]],
            "concept": lobe.understand(best.word).concept if best.root else "",
            "family": _family(lobe, best) if best.kind == "فعل" else [],
            "sense": None,
        }
        mine = next((known[bare(h.word)] for h in found[:3] if bare(h.word) in known), None)
        if mine:
            sensed = life.words.means(mine)
            item["sense"] = {"name": SENSED[sensed], **_lived(life, sensed)}
        out.append(item)
    return out


def _family(lobe: Language, verb) -> list[dict]:
    out = []
    for concept in CONCEPTS[1:]:
        try:
            said = lobe.derive(verb.word, concept)
        except ValueError:  # ما لا يُشتق قياسًا، كمصدر الثلاثي
            continue
        out.append({"concept": concept, "word": said.word, "sure": said.certainty})
    return out


def _lived(life: Life, sensed: int) -> dict:
    """ما يعرفه هذا الجسد من الكلمة: أماكنها في ذاكرته، أو كم مرة فعلها."""
    if sensed < len(SEEN):
        y, x = np.nonzero(life.mind.places.what[0][..., sensed] > 0)
        cells = np.stack([x, y], 1) - ws.REACH + life.home
        return {"cells": cells[(cells >= 0).all(1) & (cells < 16).all(1)].tolist()}
    kind = sensed - len(SEEN)
    return {"times": sum(e[1] == kind for e in life.voice.lived), "act": KINDS[kind]}


def person(traits: dict[str, float], steps: list[dict]) -> dict:
    """يعيش الأحداث والساعات بالترتيب. كل خطوة {"event": {...}} أو {"hours": n}."""
    one, inner = Nafs(Person(**traits)), {}
    path = [(one.state - one.baseline).tolist()]
    for step in steps:
        if "event" in step:
            inner = one.live(Event(**step["event"]))
        else:
            for _ in range(int(step["hours"]) // 2):
                one.rest(2)
        path.append((one.state - one.baseline).tolist())
    return {"names": EMOTIONS, "path": path, "inner": {k: v for k, v in inner.items() if k not in EMOTIONS}}


def future(state: list[float], plans: list[list[float]], years: int = 10) -> dict:
    """عشر سنوات بكل قرار. بلا ذكريات: بظروف الناس المعتادة وبلا حظ."""
    mind = Hippocampus()
    lives = [np.repeat(np.array([p], np.float32), years, 0) for p in plans]
    paths = [[state, *mind.imagine(state, p, 1)[0].tolist()] for p in lives]
    return {"names": LIFE, "choices": DECISION, "paths": paths, "better": mind.decide(state, lives)}


class App:
    """ما تناديه الصفحة: اسم وطلب، والجواب JSON. وحياته في `folder` إن وُجدت."""

    def __init__(self, folder: str, tell=lambda *_: None) -> None:
        self.folder, self.tell, self.trouble = folder, tell, ""
        self.ear, self.lobe = Ear.load(), Language.load()
        self.life = self.talker = None
        if (Path(folder) / "notes.json").exists():
            try:
                self.life = Life.wake(folder)
            except (KeyError, TypeError, ValueError, OSError) as e:
                self.trouble = f"{type(e).__name__}: {e}"
        if self.life is None:
            self.life = Life(int(np.random.default_rng().integers(200_000, 1_000_000)))

    def call(self, name: str, args: str) -> str:
        return json.dumps(getattr(self, f"on_{name}")(**json.loads(args)), ensure_ascii=False)

    async def talk(self, name: str, args: str, pixels=None) -> str:
        """المحادثة (`talk.py`). تنتظر الشبكة أحيانًا، فلا تمرّ من `call`. و`pixels` بايتات الصورة إن وُجدت."""
        if self.talker is None:  # تُحمَّل بعد أن يبدأ يعيش، فلا تؤخر أول نبضة
            from talk import Talk

            self.talker = Talk(self.folder)
        more = json.loads(args) | ({} if pixels is None else {"pixels": pixels})
        if name == "say":
            more["life"] = self.life
        return json.dumps(await getattr(self.talker, name)(**more), ensure_ascii=False)

    def news(self) -> str:
        return json.dumps(self.talker.news(), ensure_ascii=False)

    def on_run(self, beats: int = 0) -> dict:
        for _ in range(beats):
            self.life.beat()
        return self.life.frame()

    def on_push(self, way: str) -> dict:
        self.life.push = ACTIONS.index(way)
        return self.on_run(1)

    def on_flip(self, on: bool) -> dict:
        self.life.flip(on)
        return self.life.frame()

    def on_move(self, seed: int, fresh: bool) -> dict:
        self.life.move(seed, fresh)
        return self.life.frame()

    def on_ask(self) -> dict:
        self.life.ask()
        return self.life.frame()

    def on_save(self) -> bool:
        self.life.save(self.folder)
        return True

    def on_exam(self, seeds: list[int], ticks: int) -> list[dict]:
        return exam(seeds, ticks, self.tell)

    def on_lab(self, seed: int, ticks: int) -> dict:
        return lab(seed, ticks, self.tell)

    def on_hear(self, text: str) -> list[dict]:
        return hear(self.ear, self.lobe, text, self.life)

    def on_person(self, **ask) -> dict:
        return person(**ask)

    def on_future(self, **ask) -> dict:
        return future(**ask)
