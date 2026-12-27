"""فص اللغة: منطقتان تعلّمتا من قاموس عربي جمعه بشر، وأوزانهما في weights/language.npz.

فيرنيكه تفهم: أصوات الكلمة ← جذرها ومفهومها. وبروكا تنتج: فعل ومفهوم مطلوب ← كلمة صوتًا صوتًا.
كل حرف في الناتج إما منسوخ من موضع في الكلمة المسموعة أو مضاف إليها، والشبكة تتعلم أيّهما. فالذي
تتعلمه هو الوزن لا الكلمات، ولذلك تعمل على جذر لم تره قط.

تحتاج الكلمة مشكولة: التشكيل هو أصواتها، و«كتب» وحدها قد تكون كَتَبَ أو كُتُب.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from nafs import WEIGHTS

LETTERS = "ءابتثجحخدذرزسشصضطظعغفقكلمنهوية"  # «ا» همزة الوصل وحدها؛ ألف المدّ حركة طويلة
END = len(LETTERS)  # نهاية الكلمة
VOWELS = "0aiuAIU"  # سكون، ثلاث حركات قصيرة، ثلاث طويلة
CONCEPTS = ("فعل", "فاعل", "مفعول", "مصدر")
VERB, NOUN = CONCEPTS.index("فعل"), CONCEPTS.index("مصدر")
SLOTS = 7  # أصوات أطول كلمة، ومعها النهاية
ROOT = 4

Sounds = tuple[tuple[str, str], ...]  # (حرف، حركته)


# ————— بين الكتابة والأصوات —————

_MARKS = "\u064b-\u0652"
_SHORT = {"\u064e": "a", "\u064f": "u", "\u0650": "i", "\u064b": "a", "\u064c": "u", "\u064d": "i"}
_FATHA, _SHADDA, _SUKUN = "\u064e", "\u0651", "\u0652"
_WRITTEN = {
    "0": _SUKUN,
    "a": _FATHA,
    "i": "\u0650",
    "u": "\u064f",
    "A": "\u064eا",
    "I": "\u0650ي",
    "U": "\u064fو",
}
_SAME = str.maketrans({**dict.fromkeys("أإؤئ", "ء"), "ٱ": "ا", "ـ": None, "\u200e": None, "\u200f": None})


def sounds(word: str) -> Sounds:
    """الكلمة المشكولة ← أصواتها. الحرف المشدّد صوتان، وحركة الإعراب في آخر الاسم تُسقط."""
    text = re.sub(f"إ(?![{_MARKS}])", "إ\u0650", word.strip())
    text = re.sub(f"^أ(?![{_MARKS}])", "أ" + _FATHA, text)
    text = text.replace("آ", "ء" + _FATHA + "ا").replace("\u0670", "ا").translate(_SAME)
    pairs = re.findall(f"([^{_MARKS}])([{_MARKS}]*)", text)
    out: list[list[str]] = []
    for i, (letter, marks) in enumerate(pairs):
        vowel = next((_SHORT[m] for m in marks if m in _SHORT), None)
        after = pairs[i + 1][0] if i + 1 < len(pairs) else ""
        if letter in "اى":
            if not out:
                out.append(["ا", vowel or "i"])
            elif out[-1][1] in "0a":
                out[-1][1] = "A"
            else:
                raise ValueError(f"ألف بعد حركة لا تناسبها في «{word}»")
            continue
        if letter not in LETTERS:
            raise ValueError(f"«{letter}» في «{word}» ليس حرفًا عربيًا")
        # واو أو ياء بلا حركة: مدّ لما قبلها، إلا إذا جاء بعدها ما يحرّكها
        if out and letter in "وي" and vowel is None and _SHADDA not in marks and after not in ("ا", "ى", "ة"):
            unmarked = not marks and not pairs[i - 1][1] and out[-1][1] == "0"
            if out[-1][1] == {"و": "u", "ي": "i"}[letter] or unmarked:
                out[-1][1] = {"و": "U", "ي": "I"}[letter]
                continue
        if _SHADDA in marks:
            out.append([letter, "0"])
        out.append([letter, vowel or ("a" if after == "ة" else "0")])
    if not out:
        raise ValueError("كلمة فارغة")
    if out[-1][1] in "iu" or re.search("[\u064b-\u064d]", pairs[-1][1]):
        out[-1][1] = "0"
    vowels = "".join(v for _, v in out)
    # العربية لا تبدأ بساكن، ولا يتوالى في وسطها ساكنان، ولا يلي المدَّ فيه ساكن إلا مشدّدًا (شَادّ)
    after_long = any(
        out[i][1] in "AIU" and out[i + 1][1] == "0" and out[i + 1][0] != out[i + 2][0]
        for i in range(len(out) - 2)
    )
    if vowels[0] == "0" or "00" in vowels[:-1] or after_long:
        raise ValueError(f"تشكيل «{word}» ناقص")
    if len(out) >= SLOTS:
        raise ValueError(f"«{word}» أطول من {SLOTS - 1} أصوات")
    return tuple((c, v) for c, v in out)


def _seat(before: tuple[str, str] | None, vowel: str, last: bool) -> str:
    """كرسي الهمزة بحسب حركتها وما قبلها."""
    if before is None:
        return "إ" if vowel in "iI" else "أ"
    letter, prior = before
    if last:
        return {"a": "أ", "i": "ئ", "u": "ؤ"}.get(prior, "ء")
    if vowel in "iI" or prior in "iI" or (letter == "ي" and prior == "0"):
        return "ئ"
    if vowel in "uU" or prior == "u":
        return "ؤ"
    return "ء" if prior in "AU" else "أ"


def write(word: Sounds) -> str:
    """الأصوات ← كلمة مشكولة بالإملاء المعتاد."""
    out = ""
    for i, (letter, vowel) in enumerate(word):
        last = i == len(word) - 1
        if not last and vowel == "0" and word[i + 1][0] == letter:
            continue  # أول المشدّد، تكتبه الشدّة بعده
        doubled = i > 0 and word[i - 1] == (letter, "0")
        if letter == "ء":
            letter = _seat(word[i - 1] if i else None, vowel, last and vowel not in "AIU")
        mark = "" if last and vowel == "0" else _WRITTEN[vowel]
        # «دَعَا» و«رَمَى» لا يفرّق الصوت بينهما، فالألف في الثلاثي الناقص اختيار
        if last and vowel == "A" and (len(word) > 2 or letter == "أ") and letter != "ي":
            mark = _FATHA + "ى"
        elif letter == "أ" and vowel == "A":
            letter, mark = "آ", ""
        out += letter + _SHADDA * doubled + mark
    return out


def encode(word: Sounds) -> np.ndarray:
    """(SLOTS, 2): رقم الحرف ورقم الحركة. ما بعد الكلمة (END, -1)."""
    out = np.full((SLOTS, 2), (END, -1), np.int8)
    for i, (letter, vowel) in enumerate(word):
        out[i] = LETTERS.index(letter), VOWELS.index(vowel)
    return out


def decode(letters: np.ndarray, vowels: np.ndarray) -> Sounds:
    n = int(np.argmax(np.append(letters, END) == END))
    return tuple((LETTERS[c], VOWELS[v]) for c, v in zip(letters[:n], vowels[:n], strict=True))


def is_bare(verb: Sounds) -> bool:
    """فعل ثلاثي مجرّد؟ مصدره سماعي (كَتْب، شُرْب، ذَهاب) فلا وزن يُتعلَّم له."""
    vowels = "".join(v for _, v in verb)
    if len(verb) == 2:
        return vowels in ("aA", "Aa")  # دَعَا، قَالَ
    return vowels in ("aaa", "aia", "aua") or (vowels == "a0a" and verb[1][0] == verb[2][0])


# ————— المنطقة الواحدة —————


@dataclass(frozen=True, slots=True)
class Shape:
    """ما تنتجه منطقة: حروف، ومعها اختيارات من قائمة مغلقة."""

    letters: int
    choices: int
    options: int
    asked: int  # كم مفهومًا يمكن أن يُطلب منها مع الكلمة

    @property
    def inputs(self) -> int:
        return SLOTS * (END + 1 + len(VOWELS)) + SLOTS * (SLOTS - 1) // 2 + self.asked

    @property
    def outputs(self) -> int:
        return self.letters * (SLOTS + END + 1) + self.choices * self.options


AREAS = {
    "wernicke": Shape(letters=ROOT, choices=1, options=len(CONCEPTS), asked=0),
    "broca": Shape(letters=SLOTS, choices=SLOTS, options=len(VOWELS), asked=len(CONCEPTS)),
}
PARAMS = ("w1", "b1", "w2", "b2")


def features(shape: Shape, word: np.ndarray, asked: np.ndarray | None, dtype=np.float32) -> np.ndarray:
    """(N, SLOTS, 2) ← (N, X): كل حرف وكل حركة، وأيّ الأصوات متطابقة، والمفهوم المطلوب."""
    n, letters, vowels = len(word), word[:, :, 0], word[:, :, 1]
    one = np.zeros((n, SLOTS, END + 1 + len(VOWELS)), dtype)
    row, slot = np.indices((n, SLOTS))
    one[row, slot, letters] = 1
    real = vowels >= 0
    one[row[real], slot[real], END + 1 + vowels[real]] = 1
    i, j = np.triu_indices(SLOTS, 1)
    parts = [one.reshape(n, -1), (letters[:, i] == letters[:, j]) & real[:, j]]
    if shape.asked:
        parts.append(np.eye(shape.asked, dtype=dtype)[asked])
    x = np.hstack(parts).astype(dtype)
    assert x.shape == (n, shape.inputs)
    return x


def softmax(a: np.ndarray) -> np.ndarray:
    e = np.exp(a - a.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def forward(shape: Shape, p: dict, word: np.ndarray, x: np.ndarray):
    """نشاط الخلايا (N, H)، ودرجات كل حرف (N, L, SLOTS نسخًا + END+1 إضافةً)، ودرجات الاختيارات."""
    h = np.tanh(x @ p["w1"] + p["b1"])
    out = h @ p["w2"] + p["b2"]
    cut = shape.letters * (SLOTS + END + 1)
    letters = out[:, :cut].reshape(len(x), shape.letters, -1)
    letters[:, :, :SLOTS] = np.where(word[:, None, :, 0] == END, -1e9, letters[:, :, :SLOTS])
    return h, letters, out[:, cut:].reshape(len(x), shape.choices, shape.options)


def recall(shape: Shape, p: dict, word: np.ndarray, asked: np.ndarray | None = None):
    """الحروف (N, L)، والاختيارات (N, C)، واحتمال الجواب كله (N,)."""
    _, letters, choices = forward(shape, p, word, features(shape, word, asked))
    prob = softmax(letters)
    total = prob[:, :, SLOTS:].copy()
    for s in range(SLOTS):  # الحرف نفسه قد يأتي من أكثر من موضع
        total[np.arange(len(word)), :, word[:, s, 0]] += prob[:, :, s]
    said, sure = total.argmax(-1), softmax(choices).max(-1)
    if shape.choices == shape.letters:
        sure = np.where(said == END, 1, sure)  # لا حركة بعد نهاية الكلمة
    return said, choices.argmax(-1), total.max(-1).prod(-1) * sure.prod(-1)


# ————— الفص —————


@dataclass(frozen=True, slots=True)
class Meaning:
    root: str
    concept: str
    certainty: float  # احتمال الجواب عند الشبكة. ينخفض مثلًا حين يلتبس أصل الألف بين الواو والياء


@dataclass(frozen=True, slots=True)
class Said:
    word: str
    certainty: float  # تحت 0.5 قد لا تكون الكلمة عربية أصلًا


class Language:
    def __init__(self, areas: dict[str, dict[str, np.ndarray]]) -> None:
        self.areas = areas

    @classmethod
    def load(cls, path: Path = WEIGHTS / "language.npz") -> Language:
        with np.load(path, allow_pickle=False) as f:
            return cls({a: {k: f[f"{a}_{k}"] for k in PARAMS} for a in AREAS})

    def understand(self, word: str) -> Meaning:
        """فيرنيكه: «مَكْتُوب» ← الجذر كتب، والمفهوم مفعول."""
        heard = encode(sounds(word))[None]
        letters, concept, sure = recall(AREAS["wernicke"], self.areas["wernicke"], heard)
        root = "".join(LETTERS[c] for c in letters[0] if c != END)
        return Meaning(root, CONCEPTS[concept[0, 0]], float(sure[0]))

    def derive(self, verb: str, concept: str) -> Said:
        """بروكا: «كَتَبَ» و«مفعول» ← «مَكْتُوب»."""
        if concept not in CONCEPTS or concept == CONCEPTS[VERB]:
            raise ValueError(f"المفهوم واحد من {CONCEPTS[1:]}، وليس «{concept}»")
        said = sounds(verb)
        if said[-1][1] not in "aA":
            raise ValueError(f"المطلوب فعل ماضٍ مثل كَتَبَ، وليس «{verb}»")
        if concept == CONCEPTS[NOUN] and is_bare(said):
            raise ValueError(f"مصدر الثلاثي سماعي، ولا وزن يُشتق به من «{verb}»")
        want = np.array([CONCEPTS.index(concept)])
        letters, vowels, sure = recall(AREAS["broca"], self.areas["broca"], encode(said)[None], want)
        return Said(write(decode(letters[0], vowels[0])), float(sure[0]))

    def like(self, example: str, verb: str) -> Said:
        """القياس: كلمة من هذا الفعل على مثال تلك. «مَكْتُوب» و«شَرِبَ» ← «مَشْرُوب»."""
        return self.derive(verb, self.understand(example).concept)
