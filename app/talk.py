"""المحادثة: تكتب له فيردّ. ذاكرتان تجيبان، ويُقال أيهما أجابت.

    جسده     ما عاشه على خريطته: أين الشيء، وماذا فعل، وإلى أين يذهب. تقوله شبكة الترتيب، ويُقابَل بالعالم
    زبير     كل ما عداه: دماغ زبير كما هو في تطبيقه، بشبكات الفهم والإملاء والصرف والصوت والعين والبحث

مسارات زبير تُنادى من `zubair/web/app.py` نفسه، فلا يُعاد هنا شيء من منطقه. والمستبدل غلافه وحده: رسم صفحته، والخيوط
التي لا وجود لها في المتصفح.
"""

from __future__ import annotations

import asyncio
import base64
import sys
from dataclasses import asdict
from importlib import import_module
from pathlib import Path

import numpy as np
from asked import Asked
from starlette.requests import Request
from zubair.brain.brain import Zubair
from zubair.brain.core.eyes import frame_from_rgba
from zubair.brain.core.persist import FileStorage

import train_voice as tv
import workspace as ws
from awareness import NEEDS
from motor import KINDS
from sentence import Meaning, Quality, Thing, Verb
from voice import ME, SEEN, THINGS, VERBS, Said

_WEB = Path(import_module("zubair.web").__file__).parent
for _folder in ("static", "templates"):  # صفحة زبير لا تُعرض هنا، ولا يبدأ تطبيقه بلا مجلديها
    (_WEB / _folder).mkdir(exist_ok=True)
web = import_module("zubair.web.app")

SEE = Verb("رَأَى", "يَرَى")
DO = Verb("فَعَلَ", "يَفْعَلُ")
KEPT = ("أكل", "شرب", "نوم")  # ما تحفظه ذاكرته من أفعاله (`voice.Voice.notice`)
READABLE = 0.5  # أقل ثقة لقارئ الحروف يُعرض معها ما قرأ


class Form(Request):
    """طلب إلى مسار من مسارات زبير، بلا شبكة: حقوله معه."""

    def __init__(self, **fields: str) -> None:
        super().__init__({"type": "http", "method": "POST", "headers": [], "query_string": b"", "path": "/"})
        self.fields = fields

    async def form(self) -> dict[str, str]:
        return self.fields


async def _here(work, *args, **more):
    return work(*args, **more)


async def _no_panel(tab: str) -> str:
    return ""


class Body:
    """ما يقوله هذا الجسد عن حياته حين يُسأل. `life` من `life.Life`."""

    def __init__(self) -> None:
        self.asked = Asked.load()

    def answer(self, life, text: str) -> dict | None:
        """الجواب، أو None إن لم يكن الكلام عن حياته."""
        ask, about, sure = self.asked.read(text)
        if ask == "غيره":
            return None
        out = {"أين": self._where, "فعل": self._did, "حاجة": self._need}
        if ask in out:
            said = out[ask](life, about)
        else:
            said = {"الآن": self._now, "بعد": self._next, "قبل": self._last}[ask](life)
        return {"who": "جسده", "asked": [ask, about, sure], "text": "", "true": None, "cells": [], "note": ""} | said

    def _tell(self, life, m: Meaning) -> str:
        return life.speaker.say(m).text

    def _said(self, said: Said | None, true) -> dict:
        return {"text": said.sentence.text, "true": bool(true(said))} if said else {"note": "لا يذكر شيئًا يقوله"}

    def _where(self, life, about: str) -> dict:
        sensed, mind = SEEN.index(about), life.mind
        name = life.words.name(sensed)
        if name is None:
            return {"note": f"لم يتعلم اسمًا لهذا: {about}"}
        known = Thing(name, THINGS[name].feminine, known=True)
        y, x = np.nonzero(mind.places.what[0][..., sensed] > 0)
        cells = np.stack([x, y], 1) - ws.REACH
        world = cells + life.home
        inside = (world >= 0).all(1) & (world < 16).all(1)
        cells, world = cells[inside], world[inside]
        if not len(cells):
            return {"text": self._tell(life, Meaning(ME, SEE, known, tense="ماضٍ", negative=True)), "true": True}
        step = cells - mind.here[0]
        near = int(np.abs(step).sum(1).argmin())
        (dx, dy), far = step[near], int(np.abs(step[near]).sum())
        if far <= 1:
            m = Meaning(known, Quality("قَرِيب"))
        else:
            side = ("شَرْق" if dx > 0 else "غَرْب") if abs(dx) >= abs(dy) else ("جَنُوب" if dy > 0 else "شَمَال")
            m = Meaning(known, place=("في", Thing(side, known=True)))
        real = life.real_cells(sensed)
        true = tuple(world[near].tolist()) in real
        note = f"يتذكر {len(cells)}، والأقرب على بُعد {far}"
        return {"text": self._tell(life, m), "true": true, "cells": world.tolist(), "note": note}

    def _did(self, life, about: str) -> dict:
        kind = KINDS.index(about)
        if about not in KEPT:
            return {"note": f"ذاكرته لا تحفظ هذا الفعل: {about}"}
        past = [e for e in life.voice.lived if e[1] == kind]
        if past:
            said = life.voice._say(*past[-1][1:], "ماضٍ")
            note = f"{len(past)} مرة في آخر {len(life.voice.lived)} شيء يتذكره"
            return self._said(said, lambda _: kind in life.truly) | {"note": note}
        verb = life.words.name(len(SEEN) + kind)
        if verb not in VERBS:
            return {"note": f"لم يتعلم فعلًا لهذا: {about}"}
        m = Meaning(ME, VERBS[verb], tense="ماضٍ", negative=True)
        return {"text": self._tell(life, m), "true": kind not in life.truly}

    def _now(self, life) -> dict:
        if life.last:
            return self._said(life.voice.now(life.last), lambda s: tv._true(s, life.did))
        said = life.voice.intend()
        if said:
            return {"text": said.sentence.text, "note": "هذا ما ينويه، ولم يبلغه بعد"}
        return {"note": "لا يفعل الآن شيئًا له اسم عنده"}

    def _next(self, life) -> dict:
        said = life.voice.intend()
        if said:
            return {"text": said.sentence.text, "cells": [life.frame()["goal"]]}
        return {"note": "لا هدف عنده الآن، يمشي بعادته"}

    def _last(self, life) -> dict:
        said = life.voice.remember()
        if said is None:
            return {"text": self._tell(life, Meaning(ME, DO, tense="ماضٍ", negative=True)), "note": "لا ذكرى عنده بعد"}
        return self._said(said, lambda s: tv._true(s, life.did))

    def _need(self, life, about: str) -> dict:
        """رقم من جسده، بلا جملة: ربط كلمة شعور برقم تمثيل."""
        need = about.removeprefix("حاجة: ")
        return {"need": [need, life.frame()["needs"][NEEDS.index(need)][1]], "note": "يُقاس من جسده الآن"}


class Talk:
    def __init__(self, folder: str) -> None:
        self.body, self.root, self.lines, self.seen = Body(), Path(folder) / "zubair", [], 0
        self.living: asyncio.Task | None = None

    async def wake(self) -> dict:
        """يوقظ دماغ زبير. وُلد جديدًا هنا: دماغك في تطبيق زبير لا يصل إلى هذا التطبيق."""
        if sys.platform == "emscripten":
            asyncio.to_thread = _here  # لا خيوط في المتصفح
        web._panel, web._read_panel, web._header = _no_panel, str, dict
        state = web.STATE
        state.storage = FileStorage(self.root)
        lost = self._unreadable()
        state.child = await Zubair.create(storage=state.storage, heritage=True)
        state.touch()
        self.living = asyncio.create_task(web._life_loop())  # يبادر ويتعلم وحده كما في تطبيقه
        return {"facts": state.child.metrics.facts, "curious": state.child.curious, "lost": self._unreadable() > lost}

    def _unreadable(self) -> int:
        """زبير لا يمحو دماغًا لم يستطع قراءته، بل ينسخه جانبًا ويولد من جديد. فيُقال ذلك ولا يُسكت عنه."""
        return len(list(self.root.glob("*unreadable*")))

    @property
    def child(self) -> Zubair:
        return web.STATE.require()

    def news(self) -> list[dict]:
        """ما قاله زبير منذ آخر مرة، ومنه ما بادر به وحده."""
        web.STATE.seen_at = web.time.monotonic()
        turns, self.seen = web.STATE.session.turns[self.seen :], len(web.STATE.session.turns)
        return [
            {"who": "زبير", "text": t.text, "kind": t.kind, "rank": t.rank, "judge": t.tick is not None}
            for t in turns
            if t.role == "child"
        ]

    async def _do(self, act, **fields: str) -> dict:
        web.STATE.touch()
        answer = web.json.loads((await act(Form(**fields))).body)
        found = web.STATE.session.lookup
        return {
            "said": self.news(),
            "wonder": answer.get("wonder"),
            "trouble": answer["toast"] if answer.get("bad") else None,
            "offer": found.said if found else None,
        }

    async def say(self, life, text: str) -> dict:
        mine = self.body.answer(life, text)
        if mine:
            web.STATE.touch()
            return {"said": [mine]}
        reading = web.STATE.session.reading
        reading.reset()
        out = await self._do(web.say, text=text)
        if reading.query:  # أمره بالبحث: ما وجده يُعرض بنصه ومصدره، ولا يُحفظ إلا بإذنك
            out |= {"page": self._page(reading), "said": []}  # جملته هنا تحيل إلى تبويب «يقرأ» في تطبيقه
            reading.query = ""
        return out

    def _page(self, r) -> dict:
        return {
            "title": r.image_name or r.query,
            "source": r.source,
            "warning": r.warning,
            "text": r.pending.text if r.pending else "",
            "facts": [f"{f.subject} {f.object}" for f in r.facts],
        }

    async def lookup(self, word: str) -> dict:
        return await self._do(web.say_lookup, word=word)

    async def learn(self, keep: bool) -> dict:
        return await self._do(web.say_learn, keep="1" if keep else "0")

    async def absorb(self) -> dict:
        await web.read_absorb(Form())
        return {"said": self.news(), "note": web.STATE.session.reading.note}

    async def judge(self, verdict: str, correction: str = "") -> dict:
        return await self._do(web.judge, verdict=verdict, correction=correction)

    async def curious(self, on: bool) -> bool:
        await self.child.be_curious(on)
        self.child.appetite.permitted = on
        await self.child.save()
        return self.child.curious

    async def aloud(self, text: str) -> str:
        """صوته من حنجرته، WAV بترميز base64. فارغ إن لم يكن في الكلام حروف يعرف نطقها."""
        answer = await web.aloud(Form(text=text))
        return base64.b64encode(answer.body).decode() if answer.status_code == 200 else ""

    async def see(self, width: int, height: int, pixels: bytes) -> dict:
        """ينظر إلى صورة ← ما عرفه فيها، أو لا شيء."""
        frame = frame_from_rgba(width, height, bytes(pixels))
        if frame is None:
            raise ValueError("لم تصل صورة صحيحة")
        got = self.child.see(frame)
        known = got.recognized
        return {"dark": got.dark, "salience": got.salience, "known": asdict(known) if known else None}

    async def name(self, name: str, width: int, height: int, pixels: bytes) -> dict:
        """تسمّي له ما في الصورة، فيقرن شكلها بالاسم."""
        frame = frame_from_rgba(width, height, bytes(pixels))
        got = asdict(self.child.look_at(name, frame))
        await self.child.save()
        return got

    async def print(self, width: int, height: int, pixels: bytes) -> dict:
        """يقرأ المكتوب في صورة بشبكة الحروف."""
        page = self.child.read_scan(np.frombuffer(bytes(pixels), np.uint8).reshape(height, width))
        sure = float(np.average(page.confidences, weights=[max(1, len(t)) for t in page.lines])) if page.lines else 0.0
        return {"lines": page.lines if sure >= READABLE else [], "sure": sure, "warning": page.warning_ar}
