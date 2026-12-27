"""الجملة: معنى ← كلام مرتّب، جملة أو جملًا متصلة. ست مناطق صغيرة، أوزانها في weights/sentence.npz.

    order    ما الكلمة التالية؟   تعلّمت من جمل قصيرة كتبها بشر
    mood     أي صيغة للفعل؟       ماضٍ، أو مضارع مرفوع أو منصوب أو مجزوم، بحسب ما قيل قبله
    person, feminine, plural    مع مَن يتفق الفعل أو الصفة؟
    inflect  الفعل والصيغة ← الكلمة صوتًا صوتًا، بآلة بروكا نفسها (`language.py`)

المعنى يأتي من خارج هذا الملف: هنا يُقال، ولا يُقرَّر. ولا جملة ولا قالب مكتوب: المكتوب باليد إملاء
فقط (لصق «ال» والباء والضمير)، ومفردات مغلقة (الضمائر والأدوات).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from language import SLOTS, VOWELS, Shape, Sounds, decode, encode, recall, softmax, sounds, write
from nafs import PARAMS, WEIGHTS, forward

# ————— المعنى —————

PERSONS = ("أنا", "أنتَ", "أنتِ", "هو", "هي", "نحن", "أنتم", "هم", "هنّ")
#: لكل ضمير: (الشخص، مؤنث؟، جمع؟)
PERSON_OF = (
    (1, 0, 0),
    (2, 0, 0),
    (2, 1, 0),
    (3, 0, 0),
    (3, 1, 0),
    (1, 0, 1),
    (2, 0, 1),
    (3, 0, 1),
    (3, 1, 1),
)
TENSES = ("ماضٍ", "حاضر", "مستقبل")

#: الروابط: ما تفعله بما بعدها، ولفظها. «فعلي» بعده فعل منصوب، و«اسمي» بعده اسم أو ضمير يلتصق به
LINKS = {
    "أن": ("فعلي", "أَنْ"),
    "أنّ": ("اسمي", "أَنَّ"),
    "إنّ": ("اسمي", "إِنَّ"),
    "لأنّ": ("اسمي", "لِأَنَّ"),
    "ل": ("فعلي", "لِ"),
    "كي": ("فعلي", "كَيْ"),
    "قبل أن": ("فعلي", "قَبْلَ أَنْ"),
    "بعد أن": ("فعلي", "بَعْدَ أَنْ"),
    "عندما": ("ظرفي", "عِنْدَمَا"),
    "إذا": ("ظرفي", "إِذَا"),
    "لكنّ": ("اسمي", "لَكِنَّ"),
    "و": ("عطف", "وَ"),
    "ف": ("عطف", "فَ"),
    "ثم": ("عطف", "ثُمَّ"),
}
EFFECTS = ("فعلي", "اسمي", "ظرفي", "عطف")
#: ما يكمّل الفعل («أريد أن…»)، وما يبيّن سببه أو غايته أو وقته أو شرطه. والباقي يصل جملة بجملة
COMPLEMENTS, SIDES = ("أن", "أنّ", "إنّ"), ("لأنّ", "ل", "كي", "قبل أن", "بعد أن", "عندما", "إذا")


def person_number(person: int, feminine: int, plural: int) -> int:
    """رقمه في PERSONS. المتكلم لا جنس له في التصريف، و«أنتنّ» تُقال «أنتم»."""
    feminine = feminine and (person == 3 or (person == 2 and not plural))
    return PERSON_OF.index((person, int(feminine), plural))


PREPOSITIONS = ("ب", "في", "من", "ل", "على", "إلى", "مع", "عن")


@dataclass(frozen=True, slots=True)
class Pronoun:
    name: str  # من PERSONS

    def __post_init__(self) -> None:
        if self.name not in PERSONS:
            raise ValueError(f"الضمير واحد من {PERSONS}، وليس «{self.name}»")


@dataclass(frozen=True, slots=True)
class Thing:
    """اسم. جمع غير العاقل يُعطى مؤنثًا مفردًا، كما تعامله العربية: الأشجار كبيرة."""

    word: str  # بلا «ال»
    feminine: bool = False
    plural: bool = False
    known: bool = False  # معرّف بـ«ال»
    named: bool = False  # معرّف بنفسه: اسم علم أو «بَيْتِي»


@dataclass(frozen=True, slots=True)
class Verb:
    past: str  # أَكَلَ
    present: str  # يَأْكُلُ


@dataclass(frozen=True, slots=True)
class Quality:
    """صفة بالمذكر المفرد: جَمِيل، أو ما تشتقه بروكا مثل نَائِم."""

    word: str


@dataclass(frozen=True, slots=True)
class Link:
    """معنى موصول بغيره: Link("لأنّ", معنى)."""

    word: str  # من LINKS
    meaning: Meaning

    def __post_init__(self) -> None:
        if self.word not in LINKS:
            raise ValueError(f"الرابط واحد من {tuple(LINKS)}، وليس «{self.word}»")


@dataclass(frozen=True, slots=True)
class Meaning:
    """ما يُراد قوله، بلا ترتيب. `who` لازم، ومعه خبر واحد على الأقل."""

    who: Pronoun | Thing
    what: Verb | Quality | Thing | None = None
    whom: Pronoun | Thing | None = None
    place: tuple[str, Thing] | None = None  # (حرف الجر، الاسم)
    when: str | None = None  # ظرف جاهز: الآنَ، غَدًا
    tense: str = "حاضر"
    negative: bool = False
    clause: Link | None = None  # يكمّل الفعل، من COMPLEMENTS: أُرِيدُ أَنْ آكُلَ
    side: Link | None = None  # سبب أو غاية أو وقت أو شرط، من SIDES: لِأَنِّي جَائِع

    def __post_init__(self) -> None:
        for link, allowed in ((self.clause, COMPLEMENTS), (self.side, SIDES)):
            if link is not None and link.word not in allowed:
                raise ValueError(f"الرابط هنا واحد من {allowed}، وليس «{link.word}»")
        if self.tense not in TENSES:
            raise ValueError(f"الزمن واحد من {TENSES}، وليس «{self.tense}»")
        if self.what is None and self.place is None:
            raise ValueError("معنى بلا خبر: لا فعل ولا صفة ولا مكان")
        if self.whom is not None and not isinstance(self.what, Verb):
            raise ValueError("المفعول يحتاج فعلًا")
        if self.place is not None and self.place[0] not in PREPOSITIONS:
            raise ValueError(f"حرف الجر واحد من {PREPOSITIONS}، وليس «{self.place[0]}»")


# ————— المعنى أرقامًا، كما تراه الشبكات —————

PIECES = ("what", "who", "whom", "prep", "place", "when", "clause", "side")
PARTICLES = ("كان", "ليس", "لم", "لا", "لن", "غير", "ما", "س", "سوف")
TOKENS = (*PIECES, *PARTICLES, "END")
T = {name: i for i, name in enumerate(TOKENS)}
END = T["END"]
NEGATIONS, FUTURE = [T[k] for k in ("ليس", "لم", "لا", "لن", "غير", "ما")], [T["س"], T["سوف"]]
#: أعمدة المعنى. النوع: 0 غائب، 1 ضمير، 2 معرّف بـ«ال»، 3 معرّف بنفسه، 4 نكرة
NOUN = ("kind", "person", "feminine", "plural")
COLUMNS = (
    *(f"{n}_{k}" for n in ("who", "whom", "place") for k in NOUN),
    "prep",  # 0 غائب، ثم PREPOSITIONS، ثم غيرها
    "what",  # 1 فعل، 2 صفة، 3 اسم أو ما يقوم مقامه: «في البيت» في «أنا في البيت»
    "what_known",
    "when",
    "negative",
    "tense",
    "inside",  # الجملة نفسها بعد رابط: 0 لا، ثم EFFECTS
    "clause",  # 0 غائب، ثم COMPLEMENTS
    "side",  # 0 غائب، ثم SIDES
)
C = {name: i for i, name in enumerate(COLUMNS)}
MOODS = ("ماضٍ", "مرفوع", "منصوب", "مجزوم")
PAST = MOODS.index("ماضٍ")


def _noun(n: Pronoun | Thing | None) -> list[int]:
    if n is None:
        return [0, 0, 0, 0]
    if isinstance(n, Pronoun):
        return [1, *PERSON_OF[PERSONS.index(n.name)]]
    return [2 if n.known else 3 if n.named else 4, 3, int(n.feminine), int(n.plural)]


def numbers(m: Meaning, inside: str | None = None) -> np.ndarray:
    """inside: الرابط الذي تُقال الجملة بعده."""
    kind = 3 if m.what is None else 1 + (Verb, Quality, Thing).index(type(m.what))
    extra = m.place if m.what is not None else None  # بلا فعل ولا صفة، المكان هو الخبر
    prep, place = (0, None) if extra is None else (1 + PREPOSITIONS.index(extra[0]), extra[1])
    defined = isinstance(m.what, Thing) and (m.what.known or m.what.named)
    rest = [prep, kind, defined, m.when is not None, m.negative, TENSES.index(m.tense)]
    rest += [0 if inside is None else 1 + EFFECTS.index(LINKS[inside][0])]
    rest += [0 if m.clause is None else 1 + COMPLEMENTS.index(m.clause.word)]
    rest += [0 if m.side is None else 1 + SIDES.index(m.side.word)]
    return np.array([*_noun(m.who), *_noun(m.whom), *_noun(place), *rest], np.int8)


def features(meaning: np.ndarray, said: np.ndarray, last: np.ndarray) -> np.ndarray:
    """(N, أعمدة المعنى)، وما قيل (N, TOKENS)، وآخر ما قيل (N,) أو -1 في البداية ← (N, X).

    الشبكة ترى ما بقي من المعنى، فتعرف متى انتهت.
    """
    n, col = len(meaning), lambda name: meaning[:, C[name]]
    nominal = col("what") != 1
    one = lambda v, size: np.asarray(v)[:, None] == np.arange(size)
    out = []
    for name in ("who", "whom", "place"):
        left = ~said[:, T[name]] & (col(f"{name}_kind") > 0)
        shown = [one(col(f"{name}_kind"), 5)[:, 1:], one(col(f"{name}_person"), 4)[:, 1:]]
        shown += [np.stack([col(f"{name}_feminine"), col(f"{name}_plural")], 1) > 0]
        out.append(np.hstack(shown) & left[:, None])
        if name == "who":  # صاحب الجملة يبقى في البال بعد ذكره: معه يتفق ما يأتي
            out.append(np.hstack(shown))
    out.append(one(col("prep"), len(PREPOSITIONS) + 2)[:, 1:] & ~said[:, [T["prep"]]])
    what = one(col("what"), 4)[:, 1:]
    out += [what & ~said[:, [T["what"]]], what, (col("what_known") > 0)[:, None]]
    out.append(((col("when") > 0) & ~said[:, T["when"]])[:, None])
    for name, words in (("clause", COMPLEMENTS), ("side", SIDES)):
        out.append(one(col(name), len(words) + 1)[:, 1:] & ~said[:, [T[name]]])
    out.append(one(col("inside"), len(EFFECTS) + 1)[:, 1:])
    particles = said[:, len(PIECES) : END]
    # النفي والزمن أداتهما في الجملة الاسمية غيرها في الفعلية: «غَيْر جَائِع» و«لَا آكُلُ»
    aim = 6 * nominal + 3 * col("negative") + col("tense")
    out += [particles, one(aim, 12) & ~particles.any(1)[:, None]]
    # الجملة الاسمية: خبرها صفة أو اسم أو مكان. والضمير لا يُقال وحده إن حمله فعل: «آكُلُ»
    who_left = ~said[:, T["who"]]
    carried = (col("who_kind") == 1) & ~nominal
    out += [np.stack([nominal, nominal & who_left, carried, said[:, T["what"]], ~who_left], 1)]
    x = np.hstack([*out, one(last, END), (last < 0)[:, None]]).astype(np.float32)
    assert x.shape[0] == n
    return x


CHOICES = {"order": len(TOKENS), "mood": len(MOODS), "person": 4, "feminine": 2, "plural": 2}
AGREE = ("person", "feminine", "plural")
Nets = dict[str, dict[str, np.ndarray]]


def to_inflect(meaning: np.ndarray, token: np.ndarray) -> np.ndarray:
    """المعنى كما تراه مناطق الصيغة والموافقة: «كان» و«ليس» فعلان، ولو كان الخبر صفة."""
    out = meaning.copy()
    out[np.isin(token, (T["كان"], T["ليس"])), C["what"]] = 1
    return out


def sayable(meaning: np.ndarray, said: np.ndarray, last: np.ndarray, guard: bool = True) -> np.ndarray:
    """(N, TOKENS): لا يُقال ما ليس في المعنى، ولا يُعاد ما قيل، والترتيب والأداة تتعلمهما الشبكة.

    والحارس (guard) يمنع أن تنتهي الجملة وقد نقص منها نفي أو زمن أو اسم، فينقلب المعنى.
    """
    has = np.ones((len(meaning), len(TOKENS)), bool)
    for name in ("who", "whom", "place"):
        has[:, T[name]] = meaning[:, C[f"{name}_kind"]] > 0
    for name in ("prep", "when", "clause", "side"):
        has[:, T[name]] = meaning[:, C[name]] > 0
    past, future = (meaning[:, C["tense"]] == TENSES.index(t) for t in ("ماضٍ", "مستقبل"))
    negative, verb = meaning[:, C["negative"]] > 0, meaning[:, C["what"]] == 1
    pronoun = meaning[:, C["who_kind"]] == 1
    after_name = meaning[:, C["inside"]] == 1 + EFFECTS.index("اسمي")
    if guard:
        has[:, NEGATIONS] = negative[:, None]
        has[:, FUTURE] = future[:, None]
        has[:, T["كان"]] = ~verb & (meaning[:, C["tense"]] != TENSES.index("حاضر"))
        # ضمير المفعول يلتصق بفعله: «أَرَاكَ»، فلا يُقال إلا بعده مباشرة
        attached = meaning[:, C["whom_kind"]] == 1
        after_verb = attached & (last == T["what"])
        has[:, T["whom"]] &= ~attached | after_verb
        has &= ~after_verb[:, None] | (np.arange(len(TOKENS)) == T["whom"])
        # والضمير بعد «أنّ» يلتصق بها: «لِأَنِّي»، فيُقال أولًا
        has &= ~(after_name & pronoun & (last < 0))[:, None] | (np.arange(len(TOKENS)) == T["who"])
    has &= ~said
    has[:, END] = said.any(1)
    if guard:
        dropped = pronoun & verb & ~after_name  # «آكُلُ» فيها ضميرها
        left = has[:, : len(PIECES)].copy()
        left[:, T["who"]] &= ~dropped
        left = left.any(1) | (negative & ~said[:, NEGATIONS].any(1))
        left |= future & ~said[:, [*FUTURE, T["لن"]]].any(1)
        left |= past & ~verb & ~said[:, T["كان"]]
        has[:, END] &= ~left
    return has


def arrange(
    net: dict[str, np.ndarray],
    meaning: np.ndarray,
    guard: bool = True,
    beam: int = 5,
    start: tuple[int, ...] = (),
) -> tuple[list[int], float]:
    """معنى واحد ← أرجح ترتيب عند الشبكة، واحتماله. وstart ما قيل منه فعلًا."""
    paths, done = [(start, 0.0)], []
    while paths:
        said = np.zeros((len(paths), len(TOKENS)), bool)
        for i, (path, _) in enumerate(paths):
            said[i, list(path)] = True
        last = np.array([path[-1] if path else -1 for path, _ in paths])
        m = np.tile(meaning, (len(paths), 1))
        score, can = forward(net, features(m, said, last))[1], sayable(m, said, last, guard)
        prob = softmax(np.where(can, score, -1e9))
        longer = [
            ((*path, t), total + float(np.log(prob[i, t] + 1e-12)))
            for i, (path, total) in enumerate(paths)
            for t in np.flatnonzero(can[i])
        ]
        longer = sorted(longer, key=lambda p: -p[1])[:beam]
        done += [p for p in longer if p[0][-1] == END]
        paths = [p for p in longer if p[0][-1] != END]
    path, total = max(done, key=lambda p: p[1])
    return list(path[:-1]), float(np.exp(total))


# ————— تصريف الفعل —————

#: الماضي يُسأل عنه بطريقتين: «يَقُولُ» تجعل قُلْتُ، و«يَبِيعُ» تجعل بِعْتُ، والماضي وحده لا يفرّق بينهما
INFLECT = Shape(letters=SLOTS, choices=SLOTS, options=len(VOWELS), asked=len(PERSONS) * (len(MOODS) + 1))


def asked(present: np.ndarray, mood: np.ndarray, person: np.ndarray) -> np.ndarray:
    """المضارع مرمّزًا (N, SLOTS, 2) والصيغة والشخص ← رقم السؤال."""
    size = (present[:, :, 1] >= 0).sum(1)
    stem = present[np.arange(len(present)), np.maximum(size - 2, 0), 1]
    end = present[np.arange(len(present)), size - 1, 1]
    # «يَدْعُو» واوه في آخره، ومنها دَعَوْتُ لا «دَعَيْتُ»
    u = np.isin(stem, [VOWELS.index("u"), VOWELS.index("U")]) | (end == VOWELS.index("U"))
    return np.where(mood == PAST, person + len(PERSONS) * u, len(PERSONS) * (mood + 1) + person)


LONG = {"a": "A", "i": "I", "u": "U"}


def two_hamzas(word: Sounds) -> Sounds:
    """«أَأْكُلُ» تُنطق «آكُلُ». الشبكة تقول الأولى، كما تقول «تَأْكُلُ»، وقاعدة الهمزتين تجمعهما."""
    if len(word) > 1 and word[0][0] == "ء" and word[1] == ("ء", "0") and word[0][1] in LONG:
        return ("ء", LONG[word[0][1]]), *word[2:]
    return word


# ————— الإملاء —————

PRONOUN_WORDS = ("أَنَا", "أَنْتَ", "أَنْتِ", "هُوَ", "هِيَ", "نَحْنُ", "أَنْتُمْ", "هُمْ", "هُنَّ")
ATTACHED = ("نِي", "كَ", "كِ", "هُ", "هَا", "نَا", "كُمْ", "هُمْ", "هُنَّ")
PARTICLE_WORDS = dict(zip(PARTICLES[2:], ("لَمْ", "لَا", "لَنْ", "غَيْر", "مَا", "سَ", "سَوْفَ"), strict=True))
PREPOSITION_WORDS = ("بِ", "فِي", "مِنْ", "لِ", "عَلَى", "إِلَى", "مَعَ", "عَنْ")
JOINED = ("سَ", "بِ", "لِ", "وَ", "فَ")  # تُكتب ملتصقة بما بعدها
MEETING = {"مِنْ": "\u064e", "عَنْ": "\u0650"}
SUN = "تثدذرزسشصضطظلن"
BE = Verb("كَانَ", "يَكُونُ")
#: «ليس» جامدة: لا مضارع لها ولا جذر يُقاس عليه
NOT_BE = ("لَسْتُ", "لَسْتَ", "لَسْتِ", "لَيْسَ", "لَيْسَتْ", "لَسْنَا", "لَسْتُمْ", "لَيْسُوا", "لَسْنَ")
_WE, _PLURAL_YOU, _PLURAL_THEY = PERSONS.index("نحن"), PERSONS.index("أنتم"), PERSONS.index("هم")


def noun(n: Thing) -> str:
    if not n.known:
        return n.word
    return "ال" + (n.word[0] + "\u0651" + n.word[1:] if n.word[0] in SUN else n.word)


def quality(word: str, person: int) -> str:
    _, feminine, plural = PERSON_OF[person]
    return word + (("َات" if feminine else "ُون") if plural else "َة" if feminine else "")


def attach(verb: str, pronoun: Pronoun) -> str:
    if verb.endswith("وا"):
        verb = verb[:-1]
    if verb.endswith("ى"):
        verb = verb[:-1] + "ا"
    verb = re.sub("أ\u064eا$", "آ", verb)  # رَأَى + نِي = رَآنِي
    return verb + ATTACHED[PERSONS.index(pronoun.name)]


def after_link(link: str, words: list[str], who: Pronoun | Thing) -> list[str]:
    """الرابط ملفوظًا قبل جملته، وضميرها ملتصق به: لِأَنِّي، أَنَّهُ. و«أن لا» تُكتب «ألّا»."""
    effect, text = LINKS[link]
    if effect == "اسمي" and isinstance(who, Pronoun):
        if who.name == "أنا":
            return [text[: text.rindex("ن") + 1] + "\u0651\u0650ي", *words[1:]]
        return [text + ATTACHED[PERSONS.index(who.name)], *words[1:]]
    if text.endswith("أَنْ") and words[0] == "لَا":
        return [text[:-2] + "لَّا", *words[1:]]
    return [text, *words]


def join(words: Sequence[str]) -> str:
    out = ""
    for before, word in zip(["", *words], words, strict=False):
        if before == "لِ" and word.startswith("ال"):
            word = word[1:]  # لِ + البيت = لِلبيت
        elif word.startswith("ال") and before in MEETING:
            out = out.rstrip(" \u0652") + MEETING[before] + " "  # لا يلتقي ساكنان: مِنَ البيت
        out += word if word in JOINED else word + " "
    return out.strip()


# ————— الفص —————


@dataclass(frozen=True, slots=True)
class Sentence:
    text: str
    certainty: float  # احتمال الجملة كلها عند الشبكات الست


class Memory:
    """ما ذُكر قبل قليل. قاعدة مكتوبة باليد لا شبكة: أمثلة إعادة الاسم في بنك الجمل ثمانية، فلا تكفي للتعلّم.

    صاحب الجملة السابقة يصير ضميرًا، وغيره كذلك إن لم يلتبس بمذكور آخر يوافق الضمير نفسه. والملتبس يُعاد معرّفًا.
    """

    def __init__(self) -> None:
        self.heard: list[Thing] = []  # الأقدم أولًا
        self.topic: Thing | None = None

    def _pronoun(self, n: Thing) -> int:
        return person_number(3, n.feminine, int(n.plural))

    def _known(self, n: Pronoun | Thing | None) -> Pronoun | Thing | None:
        old = next((h for h in self.heard if isinstance(n, Thing) and h.word == n.word), None)
        if old is None:
            return n
        rivals = [h for h in self.heard if h is not old and self._pronoun(h) == self._pronoun(old)]
        if old is self.topic or not rivals:
            return Pronoun(PERSONS[self._pronoun(old)])
        return n if n.named else replace(n, known=True)

    def recall(self, m: Meaning) -> Meaning:
        who, whom = self._known(m.who), self._known(m.whom)
        place = m.place
        if place and any(h.word == place[1].word for h in self.heard) and not place[1].named:
            place = place[0], replace(place[1], known=True)  # «فيه» خارج ما تقوله الشبكة، فيُعاد الاسم
        return replace(m, who=who, whom=whom, place=place)

    def hear(self, m: Meaning) -> None:
        for n in (m.who, m.whom, m.place and m.place[1]):
            if isinstance(n, Thing) and all(h.word != n.word for h in self.heard):
                self.heard.append(n)
        if isinstance(m.who, Thing):
            self.topic = next(h for h in self.heard if h.word == m.who.word)


class Speaker:
    def __init__(self, nets: Nets) -> None:
        self.nets = nets

    @classmethod
    def load(cls, path: Path = WEIGHTS / "sentence.npz") -> Speaker:
        with np.load(path, allow_pickle=False) as f:
            nets = {a: {k: f[f"{a}_{k}"] for k in PARAMS} for a in CHOICES}
            return cls(nets | {"inflect": {k: f[f"inflect_{k}"] for k in ("w1", "b1", "w2", "b2")}})

    def inflect(self, verb: Verb, mood: int, person: int) -> tuple[str, float]:
        past, present = (encode(sounds(v))[None] for v in (verb.past, verb.present))
        want = asked(present, np.array([mood]), np.array([person]))
        letters, vowels, sure = recall(INFLECT, self.nets["inflect"], past if mood == PAST else present, want)
        word = write(two_hamzas(decode(letters[0], vowels[0])))
        if word.endswith(("ُو", "َو")) and person in (_PLURAL_YOU, _PLURAL_THEY):
            word += "ا"  # ألف واو الجماعة
        if mood == PAST and person == _WE:
            word = re.sub("ى$", "ا", word)  # شَرِبْنَا
        elif (given := verb.past if mood == PAST else verb.present)[-1] in "اى":
            word = re.sub(
                "\u064e[اى]$", "\u064e" + given[-1], word
            )  # دَعَا ومَشَى ويَرَى: الصوت واحد والكتابة اثنتان
        return word, float(sure[0])

    def form(self, meaning: np.ndarray, path: Sequence[int], token: int) -> tuple[int, int, float]:
        """صيغة الكلمة token التي ستُقال بعد path، ومع من تتفق، واحتمال الأحكام كلها."""
        said = np.zeros((1, len(TOKENS)), bool)
        said[0, list(path)] = True
        shown = to_inflect(meaning[None], np.array([token]))
        x = features(shown, said, np.array([path[-1] if path else -1]))
        prob = {a: softmax(forward(self.nets[a], x)[1])[0] for a in ("mood", *AGREE)}
        mood, who, feminine, plural = (int(p.argmax()) for p in prob.values())
        return mood, person_number(who, feminine, plural), float(np.prod([p.max() for p in prob.values()]))

    def say(self, m: Meaning) -> Sentence:
        words, sure = self._words(m, None, Memory())
        return Sentence(join(words), sure)

    def tell(self, *told: Meaning | Link) -> Sentence:
        """عدة معانٍ ← كلام متصل. ما ذُكر في جملة يصير ضميرًا أو معرّفًا في التي بعدها."""
        memory, text, sure = Memory(), "", 1.0
        for one in told:
            link, m = (one.word, one.meaning) if isinstance(one, Link) else (None, one)
            words, p = self._words(m, link, memory)
            text += (" " if link else ". ") * bool(text) + join(words)
            sure *= p
        return Sentence(text, sure)

    def _words(self, told: Meaning, link: str | None, memory: Memory) -> tuple[list[str], float]:
        m = memory.recall(told)
        path, sure = arrange(self.nets["order"], numbers(m, link))
        words: list[str] = []
        if path[0] in (
            T["clause"],
            T["side"],
        ):  # قيل قبل صاحب الجملة، فقد يصير ضميرًا بعده: «عِنْدَمَا نَامَ الوَلَد …»
            first = m.clause if path[0] == T["clause"] else m.side
            words, p = self._words(first.meaning, first.word, memory)
            sure, m = sure * p, memory.recall(told)
            path, p = arrange(self.nets["order"], numbers(m, link), start=(path[0],))
            sure *= p
        meaning = numbers(m, link)
        memory.hear(m)
        for i, t in enumerate(path):
            name = TOKENS[t]
            verb = BE if name == "كان" else m.what if name == "what" else None
            if name in ("clause", "side"):
                if i > 0:
                    held = m.clause if name == "clause" else m.side
                    more, p = self._words(held.meaning, held.word, memory)
                    sure *= p
                    words += more
            elif name == "ليس" or isinstance(verb, Verb | Quality):
                mood, person, p = self.form(meaning, path[:i], t)
                sure *= p
                if name == "ليس":
                    words.append(NOT_BE[person])
                elif isinstance(verb, Quality):
                    words.append(quality(verb.word, person))
                else:
                    word, p = self.inflect(verb, mood, person)
                    sure *= p
                    words.append(word)
            elif name in PARTICLE_WORDS:
                words.append(PARTICLE_WORDS[name])
            elif name == "when":
                words.append(m.when)
            elif name == "prep":
                words.append(PREPOSITION_WORDS[PREPOSITIONS.index(m.place[0])])
            elif name == "place":
                words.append(noun(m.place[1]))
            elif name == "what":
                here = m.what is None
                words += [PREPOSITION_WORDS[PREPOSITIONS.index(m.place[0])]] if here else []
                words.append(noun(m.place[1] if here else m.what))
            else:
                n = m.who if name == "who" else m.whom
                if isinstance(n, Thing):
                    words.append(noun(n))
                elif name == "who":
                    words.append(PRONOUN_WORDS[PERSONS.index(n.name)])
                else:
                    words[-1] = attach(words[-1], n)
        return after_link(link, words, m.who) if link else words, sure
