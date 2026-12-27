"""القول: ما فاز في مساحة العمل، أو ما فعله الجسد، أو ما يتذكره ← جملة. الأوزان في weights/voice.npz.

    Words   تعرف أي كلمة لأي شيء. تعلّمت من سماع كلمات والجسد يعيش (`train_voice.py`)، بلا قائمة تقول «هذا ماء»
    Voice   تختار المعنى من حال المخ، ثم تقوله شبكة الترتيب (`sentence.py`)

الزمن من مصدر الخبر لا من قاعدة لغوية: ما فاز هدفًا ولم يُبلغ بعد مستقبل، وما يفعله الآن حاضر، وما في ذاكرته ماضٍ.

المكتوب باليد: أن الهدف مكان يُذهب «إلى»ه، وصيغتا كل فعل في `VERBS` كما يعطيهما أي معجم. ولا كلمة شعور هنا: ربطها
برقم في الجسد تمثيل، فلم يُكتب.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import workspace as ws
from awareness import AT
from mind import NOWHERE, Mind
from motor import KIND_OF, KINDS
from nafs import WEIGHTS
from sentence import Meaning, Pronoun, Sentence, Speaker, Thing, Verb

#: ما يمكن أن تعنيه كلمة عند هذا الجسد: ما يُرى، ثم ما يُفعل
SEEN = ("جدار", "ماء", "شوك", "بيت", "شجيرة", "ثمرة حمراء", "ثمرة بنفسجية", "شيء جديد")
SENSED = (*SEEN, *(f"فعل: {k}" for k in KINDS))
VERBS = {
    "شَرِبَ": Verb("شَرِبَ", "يَشْرَبُ"),
    "أَكَلَ": Verb("أَكَلَ", "يَأْكُلُ"),
    "نَامَ": Verb("نَامَ", "يَنَامُ"),
    "ذَهَبَ": Verb("ذَهَبَ", "يَذْهَبُ"),
    "جَلَسَ": Verb("جَلَسَ", "يَجْلِسُ"),
    "لَمَسَ": Verb("لَمَسَ", "يَلْمِسُ"),
}
THINGS = {
    "جِدَار": Thing("جِدَار"),
    "مَاء": Thing("مَاء"),
    "شَوْك": Thing("شَوْك"),
    "بَيْت": Thing("بَيْت"),
    "شُجَيْرَة": Thing("شُجَيْرَة", feminine=True),
    "تُفَّاحَة": Thing("تُفَّاحَة", feminine=True),
    "تُوتَة": Thing("تُوتَة", feminine=True),
    "لُعْبَة": Thing("لُعْبَة", feminine=True),
}
VOCABULARY = (*THINGS, *VERBS)
ME = Pronoun("أنا")
CLEAR = 1.0  # أقل ارتباط (لوغاريتم نسبة الاحتمال) يُعتمد عليه. دونه لا يسمّي الشيء


def scene(senses: np.ndarray, action: np.ndarray) -> np.ndarray:
    """ما يحسّه لحظة سماع كلمة: (N, 273) والفعل (N,) ← (N, SENSED) بين 0 و1. الأقرب إلى الجسد أوضح."""
    n = len(senses)
    near = np.exp(-np.hypot(*np.mgrid[-2:3, -2:3]) / 1.0).reshape(-1)
    vision = senses[:, AT["vision"]].reshape(n, 8, 25).copy()
    # في الظلام تظهر الثمرة باللونين معًا، أي أن لونها لا يُرى
    dim = (vision[:, ws.RED] > 0) & (vision[:, ws.PURPLE] > 0)
    vision[:, [ws.RED, ws.PURPLE]] *= ~dim[:, None]
    seen = (vision * near).max(2)
    return np.hstack([seen, np.eye(len(KINDS), dtype=np.float32)[KIND_OF[action]]]).astype(np.float32)


class Words:
    def __init__(self, weights: np.ndarray, bias: np.ndarray) -> None:
        self.w, self.b = weights, bias  # (SENSED, VOCABULARY) و(VOCABULARY,)

    @classmethod
    def load(cls, path: Path = WEIGHTS / "voice.npz") -> Words:
        with np.load(path, allow_pickle=False) as f:
            return cls(f["w"], f["b"])

    def guess(self, x: np.ndarray) -> np.ndarray:
        """(N, SENSED) ← احتمال كل كلمة (N, VOCABULARY)."""
        z = x @ self.w + self.b
        e = np.exp(z - z.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)

    def name(self, sensed: int) -> str | None:
        """الكلمة التي يسمّي بها شيئًا، أو None إن لم يتعلم له اسمًا.

        لا تُقبل إلا إن كانت أقرب كلمة إليه، وكان هو أقرب شيء إليها: كما يفترض الطفل أن لكل شيء اسمه.
        """
        word = int(self.w[sensed].argmax())
        mine = self.w[:, word].argmax() == sensed and self.w[sensed, word] >= CLEAR
        return VOCABULARY[word] if mine else None

    def means(self, word: str) -> int:
        """ما الذي تعنيه كلمة يسمعها؟ رقمه في SENSED."""
        return int(self.w[:, VOCABULARY.index(word)].argmax())


@dataclass(frozen=True, slots=True)
class Said:
    sentence: Sentence
    tense: str
    verb: str
    thing: int | None  # رقمه في SEEN: ما قصده، ليُقارن بالعالم


class Voice:
    """لسان جسد واحد: الجسد `body` من المخ."""

    def __init__(self, mind: Mind, words: Words, speaker: Speaker, body: int = 0) -> None:
        self.mind, self.words, self.speaker, self.body = mind, words, speaker, body
        self.lived: deque[tuple[int, int, int | None]] = deque(maxlen=200)  # (النبضة، نوع الفعل، ما وقع عليه)

    def _say(self, kind: int, thing: int | None, tense: str, place: bool = False) -> Said | None:
        verb = self.words.name(len(SEEN) + kind)
        noun = None if thing is None else self.words.name(thing)
        if verb not in VERBS or (thing is not None and noun not in THINGS):
            return None  # لم يتعلم الكلمة بعد، فيسكت
        what = None if noun is None else THINGS[noun]
        m = Meaning(
            ME,
            VERBS[verb],
            whom=None if place else what,
            place=("إلى", _the(what)) if place and what else None,
            tense=tense,
        )
        return Said(self.speaker.say(m), tense, verb, thing)

    def notice(self, senses: np.ndarray, action: int) -> tuple[int, int | None] | None:
        """بعد كل نبضة: هل وقع ما يستحق أن يُحفظ؟ الطعم والماء واللمس تحسّها حواسه، لا يخبره بها العالم."""
        taste = senses[AT["taste"]]
        if taste.max() > 0:
            thing = (SEEN.index("ثمرة حمراء"), SEEN.index("ثمرة بنفسجية"), SEEN.index("ماء"))[int(taste.argmax())]
        elif KINDS[KIND_OF[action]] == "نوم" and senses[AT["proprio"]][2] > 0:
            thing = None
        else:
            return None
        event = (int(KIND_OF[action]), thing)
        self.lived.append((self.mind.now, *event))
        return event

    def intend(self, goal: np.ndarray | None = None) -> Said | None:
        """الفائز في مساحة العمل إن كان مكانًا: إلى أين سأذهب؟ و`goal` يبدّله، للامتحان وحده."""
        goal = self.mind.goal[self.body] if goal is None else goal
        if (goal == NOWHERE).all():
            return None
        x, y = goal + ws.REACH
        what = self.mind.places.what[self.body, y, x]
        if not what.max():
            return None  # مكان لم يره بعد: لا اسم له
        # ما يميّز المكان أدلّ عليه من الشجيرة التي تحمله
        thing = int(max(np.flatnonzero(what), key=lambda c: (what[c], c != ws.BUSH, c)))
        return self._say(KINDS.index("مشي"), thing, "مستقبل", place=True)

    def now(self, event: tuple[int, int | None]) -> Said | None:
        return self._say(*event, "حاضر")

    def remember(self) -> Said | None:
        """آخر ما يتذكر أنه عاشه، غير هذه اللحظة."""
        past = [e for e in self.lived if e[0] < self.mind.now]
        return self._say(*past[-1][1:], "ماضٍ") if past else None


def _the(n: Thing) -> Thing:
    return Thing(n.word, n.feminine, n.plural, known=True)
