"""القراءة: كلمة كما يكتبها الناس، بلا تشكيل، ← الكلمة الأصل بأصواتها ونوعها. الأوزان في weights/read.npz.

    «وبمكتبتها» ← مَكْتَبَة، اسم        «يكتبون» ← كَتَبَ، فعل        «كتب» ← كَتَبَ أو كُتُب... ولكلٍّ احتماله

فص اللغة (`language.py`) لا يفهم إلا كلمة مشكولة، وزبير لا يسمع إلا كلامًا بلا تشكيل. هذه المنطقة هي الوصل بينهما.

تقرأ كما يقرأ من يعرف العربية: ترى الكلمة كلها، تقرر أهي فعل أم اسم أم صفة أم أداة، ثم تنطق أصلها صوتًا بعد صوت، وكل
صوت يُختار وهي تعرف ما نطقته قبله. فالاحتمالات عن كلمات كاملة. لا قاعدة صرف مكتوبة، ولا قائمة لواصق.
"""

from __future__ import annotations

import re
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from language import LETTERS, SLOTS, VOWELS, Language, Sounds, write
from nafs import WEIGHTS

KINDS = ("اسم", "صفة", "فعل", "أداة")
VERB, TOOL = KINDS.index("فعل"), KINDS.index("أداة")
#: ما يُكتب: حروف العربية بعد طيّ ما لا يلتزم الناس بكتابته (أ إ آ ← ا، ة ← ه، ى ← ي)، كما يطويها زبير
SEEN = "ابتثجحخدذرزسشصضطظعغفقكلمنهويءئؤ"
FOLD = str.maketrans({**dict.fromkeys("أإآٱ", "ا"), "ة": "ه", "ى": "ي", "ـ": None})
WRITTEN, SPOKEN = 14, 10  # أطول كلمة مكتوبة، وأطول أصل بالأصوات
BLANK, END = len(SEEN), len(LETTERS)
AHEAD, BEHIND = 5, 2  # كم حرفًا ترى بعد موضع القراءة وقبله
JUMP = 4  # الحرف القادم يُنسخ من أحد أربعة مواضع، أو يُكرَّر السابق، أو يُضاف
ROUTES = JUMP + 1 + len(LETTERS) + 1  # نسخ، وتكرار (الشدة)، وإضافة حرف، ونهاية
#: كل حرف منطوق يُقابله حرف مكتوب أو لا شيء (ء قد تُكتب ا)
AS_SEEN = np.array([SEEN.find(c) for c in LETTERS] + [-1])

_BLOCKS = {
    "من أولها": WRITTEN * (BLANK + 1),
    "من آخرها": WRITTEN * (BLANK + 1),
    "حول الموضع": (AHEAD + BEHIND) * (BLANK + 1),
    "ما نُطق": SPOKEN * (len(LETTERS) + len(VOWELS)),
    "آخر صوتين": 2 * (len(LETTERS) + len(VOWELS)),
    "الخطوة": SPOKEN + 2,
    "النوع": len(KINDS),
}
INPUTS = sum(_BLOCKS.values())
OUTPUTS = len(KINDS) + ROUTES + len(VOWELS)
PARAMS = ("e", "b1", "w2", "b2", "w3", "b3")
STRANGE = 0.03  # كلمة لم يسمع بها قط تُصدَّق بهذا القدر أمام كلمة يعرفها. قيس على جمل التطوير
Params = dict[str, np.ndarray]


def fold(word: str) -> str:
    return re.sub("[\u064b-\u0652\u0670]", "", word).translate(FOLD)


def look(word: str) -> np.ndarray:
    """(WRITTEN,) أرقام الحروف المكتوبة، ثم BLANK."""
    text = fold(word)
    if not text or len(text) > WRITTEN or set(text) - set(SEEN):
        raise ValueError(f"«{word}» ليست كلمة عربية واحدة من {WRITTEN} حرفًا أو أقل")
    out = np.full(WRITTEN, BLANK, np.int8)
    out[: len(text)] = [SEEN.index(c) for c in text]
    return out


@dataclass(slots=True)
class State:
    """أين وصلت في كل كلمة: موضع القراءة، وما نُطق، والنوع (-1 قبل أن يُقرَّر)."""

    seen: np.ndarray  # (N, WRITTEN)
    at: np.ndarray  # (N,)
    letters: np.ndarray  # (N, SPOKEN) والباقي END
    vowels: np.ndarray  # (N, SPOKEN) والباقي -1
    kind: np.ndarray  # (N,)
    step: int

    @classmethod
    def start(cls, seen: np.ndarray) -> State:
        n = len(seen)
        blank = np.full((n, SPOKEN), END, np.int16), np.full((n, SPOKEN), -1, np.int16)
        return cls(seen, np.zeros(n, np.int16), *blank, np.full(n, -1, np.int16), 0)

    def take(self, rows: np.ndarray) -> State:
        return State(*(getattr(self, k)[rows] for k in ("seen", "at", "letters", "vowels", "kind")), self.step)

    def say(self, letter: np.ndarray, vowel: np.ndarray) -> None:
        """ينطق صوتًا، ويتقدم موضع القراءة إلى ما بعد الحرف المكتوب الذي يقابله إن وُجد قريبًا."""
        t = self.step - 1
        going = letter != END
        self.letters[going, t], self.vowels[going, t] = letter[going], vowel[going]
        where = window(self.seen, self.at, 0, JUMP) == AS_SEEN[letter][:, None]
        found = where.any(1) & going
        self.at[found] += (where.argmax(1) + 1)[found].astype(np.int16)


def window(seen: np.ndarray, at: np.ndarray, first: int, size: int) -> np.ndarray:
    """(N, size): الحروف المكتوبة من الموضع at + first، وخارج الكلمة BLANK."""
    padded = np.pad(seen, ((0, 0), (BEHIND, AHEAD + JUMP + 1)), constant_values=BLANK)
    where = np.minimum(at[:, None] + first + BEHIND + np.arange(size), padded.shape[1] - 1)
    return np.take_along_axis(padded, where, 1)


def active(s: State) -> np.ndarray:
    """(N, عدد ثابت): أرقام المدخلات المشتعلة، وINPUTS لما لا شيء فيه."""
    n, letters, vowels, wide = len(s.seen), len(LETTERS), len(VOWELS), BLANK + 1
    size = (s.seen != BLANK).sum(1)
    place = np.arange(WRITTEN)
    end = np.where(place < size[:, None], size[:, None] - 1 - place, place)
    parts, base = [place * wide + s.seen], WRITTEN * wide
    parts.append(base + end * wide + s.seen)
    base += WRITTEN * wide
    parts.append(base + np.arange(AHEAD + BEHIND) * wide + window(s.seen, s.at, -BEHIND, AHEAD + BEHIND))
    base += (AHEAD + BEHIND) * wide
    slot = np.arange(SPOKEN) * (letters + vowels)
    said = s.letters != END
    parts.append(np.where(said, base + slot + s.letters, INPUTS))
    parts.append(np.where(said, base + slot + letters + s.vowels, INPUTS))
    base += SPOKEN * (letters + vowels)
    for back in (1, 2):
        t = s.step - 1 - back
        if t >= 0:
            on, shift = said[:, t], base + (back - 1) * (letters + vowels)
            parts.append(np.where(on, shift + s.letters[:, t], INPUTS)[:, None])
            parts.append(np.where(on, shift + letters + s.vowels[:, t], INPUTS)[:, None])
        else:
            parts.append(np.full((n, 2), INPUTS))
    base += 2 * (letters + vowels)
    parts.append(np.full((n, 1), base + s.step))
    base += SPOKEN + 2
    parts.append(np.where(s.kind >= 0, base + s.kind, INPUTS)[:, None])
    return np.hstack(parts).astype(np.int32)


def dense(on: np.ndarray) -> np.ndarray:
    x = np.zeros((len(on), INPUTS + 1), np.float32)
    x[np.arange(len(on))[:, None], on] = 1
    return x[:, :INPUTS]


def forward(p: Params, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h1 = np.maximum(x @ p["e"] + p["b1"], 0)
    h2 = np.maximum(h1 @ p["w2"] + p["b2"], 0)
    return h1, h2, h2 @ p["w3"] + p["b3"]


def softmax(a: np.ndarray) -> np.ndarray:
    e = np.exp(a - a.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def routes(s: State) -> np.ndarray:
    """(N, ROUTES): أي حرف يخرج من كل طريق، و-1 لطريق لا يوصل."""
    letter_of = np.array([LETTERS.find(c) for c in SEEN] + [-1])  # ئ ؤ لا تُنسخ: صوتها ء يُضاف
    out = np.empty((len(s.seen), ROUTES), np.int16)
    out[:, :JUMP] = letter_of[window(s.seen, s.at, 0, JUMP)]
    t = s.step - 2
    out[:, JUMP] = np.where(s.letters[:, t] != END, s.letters[:, t], -1) if t >= 0 else -1
    out[:, JUMP + 1 :] = np.arange(len(LETTERS) + 1)
    return out


def letter_odds(s: State, scores: np.ndarray) -> np.ndarray:
    """(N, LETTERS + 1): احتمال كل حرف، مجموعًا على كل الطرق إليه."""
    way = routes(s)
    prob = softmax(np.where(way >= 0, scores, -1e9))
    out = np.zeros((len(way), END + 1), np.float32)
    np.add.at(out, (np.arange(len(way))[:, None], np.maximum(way, 0)), np.where(way >= 0, prob, 0))
    return out


@dataclass(frozen=True, slots=True)
class Reading:
    word: str  # الكلمة الأصل مشكولة: ماضي الفعل، ومفرد الاسم
    kind: str
    certainty: float


def print_of(kind: int, said: Sounds | str) -> int:
    """بصمة الكلمة لا لفظها: بها يعرف أسمعها من قبل أم لا. والأداة بصمتها كما تُكتب، فلا أصل لها."""
    return zlib.crc32(f"{kind}{said}".encode())


class Reader:
    def __init__(self, params: Params, known: np.ndarray | None = None) -> None:
        self.p, self.known = params, set() if known is None else set(known.tolist())

    @classmethod
    def load(cls, path: Path = WEIGHTS / "read.npz") -> Reader:
        with np.load(path, allow_pickle=False) as f:
            return cls({k: f[k].astype(np.float32) for k in PARAMS}, f["known"])

    def _trust(self, found: list[tuple[int, Sounds, float]], seen: np.ndarray) -> list[tuple[int, Sounds, float]]:
        """الشبكة تعرف ما يصحّ وزنًا، والذاكرة تعرف ما سُمع فعلًا: «مَكْتَبَة» كلمة و«مُكْتَبَة» ليست كلمة."""
        if self.known:
            text = "".join(SEEN[c] for c in seen if c != BLANK)
            found = [(k, w, p if print_of(k, w or text) in self.known else p * STRANGE) for k, w, p in found]
            total = sum(p for _, _, p in found) or 1.0
            found = [(k, w, p / total) for k, w, p in found]
        return sorted(found, key=lambda r: -r[2])

    def _scores(self, s: State) -> np.ndarray:
        # جمع صفوف المدخلات المشتعلة وحدها: 60 صفًا بدل ضرب مصفوفة كاملة
        e = np.vstack([self.p["e"], np.zeros((1, self.p["e"].shape[1]), np.float32)])
        h1 = np.maximum(e[active(s)].sum(1) + self.p["b1"], 0)
        h2 = np.maximum(h1 @ self.p["w2"] + self.p["b2"], 0)
        return h2 @ self.p["w3"] + self.p["b3"]

    def readings(self, seen: np.ndarray, beam: int = 8) -> list[list[tuple[int, Sounds, float]]]:
        """(N, WRITTEN) ← لكل كلمة قراءاتها (النوع، الأصوات، الاحتمال) من الأرجح."""
        n, k = len(seen), len(KINDS)
        s = State.start(seen)
        kind = np.log(softmax(self._scores(s)[:, :k]) + 1e-12)
        owner = np.repeat(np.arange(n), k)
        s, total = s.take(owner), kind.ravel()
        s.kind = np.tile(np.arange(k, dtype=np.int16), n)
        # الأداة («من»، «هذا») لا أصل لها يُنطق: تكفي معرفة أنها أداة
        done = [[(TOOL, (), float(p))] for p in np.exp(kind[:, TOOL])]
        go = np.flatnonzero(s.kind != TOOL)
        owner, total, s = owner[go], total[go], s.take(go)
        for t in range(1, SPOKEN + 2):
            s.step = t
            out = self._scores(s)
            letter = np.log(letter_odds(s, out[:, k : k + ROUTES]) + 1e-12)
            vowel = np.log(softmax(out[:, k + ROUTES :]) + 1e-12)
            if t > 1:
                for i in np.flatnonzero(letter[:, END] > -12):
                    said = tuple(
                        (LETTERS[c], VOWELS[v]) for c, v in zip(s.letters[i, : t - 1], s.vowels[i, : t - 1], strict=True)
                    )
                    done[owner[i]].append((int(s.kind[i]), said, float(np.exp(total[i] + letter[i, END]))))
            if t > SPOKEN:
                break
            both = (total[:, None, None] + letter[:, :END, None] + vowel[:, None, :]).reshape(len(total), -1)
            best = np.argpartition(-both, beam, 1)[:, :beam]
            row = np.repeat(np.arange(len(total)), beam)
            score, c, v = np.take_along_axis(both, best, 1).ravel(), (best // len(VOWELS)).ravel(), (best % len(VOWELS)).ravel()
            order = np.lexsort((-score, owner[row]))
            rank = np.arange(len(order)) - np.searchsorted(owner[row][order], owner[row][order])
            keep = order[(rank < beam) & (score[order] > -12)]
            if not len(keep):
                break
            owner, total, s = owner[row][keep], score[keep], s.take(row[keep])
            s.step = t
            s.say(c[keep], v[keep])
        return [self._trust(d, w)[:beam] for d, w in zip(done, seen, strict=True)]

    def read(self, word: str) -> list[Reading]:
        """قراءات الكلمة من الأرجح. الفعل بصيغة «كَتَبَ» كما يحبها فص اللغة."""
        return [Reading(spell(kind, said), KINDS[kind], p) for kind, said, p in self.readings(look(word)[None])[0]]


def spell(kind: int, said: Sounds) -> str:
    if not said:
        return ""
    if kind == VERB and said[-1][1] == "0":
        said = (*said[:-1], (said[-1][0], "a"))
    return write(said)


@dataclass(frozen=True, slots=True)
class Heard:
    word: str  # الأصل مشكولًا، أو فارغ للأداة
    kind: str
    root: str  # من فص اللغة، أو فارغ إن كانت أداة أو أطول مما يفهمه
    certainty: float  # احتمال القراءة


class Ear:
    """الوصل: كلام مكتوب كما يكتبه الناس ← القراءة ← فص اللغة."""

    def __init__(self, reader: Reader, lobe: Language) -> None:
        self.reader, self.lobe = reader, lobe

    @classmethod
    def load(cls) -> Ear:
        return cls(Reader.load(), Language.load())

    def hear(self, text: str) -> list[tuple[str, list[Heard]]]:
        """كل كلمة عربية في النص مع قراءاتها من الأرجح. وما ليس كلمة عربية يُترك."""
        words = [w for w in re.findall("[\u0621-\u0652\u0670\u0671]+", text) if _legible(w)]
        if not words:
            return []
        found = self.reader.readings(np.stack([look(w) for w in words]))
        return [(w, [self._meet(*r) for r in rs]) for w, rs in zip(words, found, strict=True)]

    def _meet(self, kind: int, said: Sounds, odds: float) -> Heard:
        word = spell(kind, said)
        try:
            root = self.lobe.understand(word).root if said and len(said) < SLOTS else ""
        except ValueError:  # قراءة ضعيفة لا تُنطق، مثل «لَامْسَ»: تبقى باحتمالها وبلا جذر
            root = ""
        return Heard(word, KINDS[kind], root, odds)


def _legible(word: str) -> bool:
    try:
        look(word)
    except ValueError:
        return False
    return True
