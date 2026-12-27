"""السؤال عن حياته: هل كلامك عمّا عاشه هذا الجسد؟ وعمّ منه؟ شبكة صغيرة، أوزانها في app/asked.npz.

    ask     غيره، أين، فعل، الآن، بعد، قبل، حاجة
    about   أي شيء يراه، أو أي فعل يفعله، أو أي حاجة في جسده

«غيره» يذهب إلى دماغ زبير كما هو. تدخل الكلمة بحروفها لا من معجم، فتُقرأ كلمة لم تُسمع في التعليم.
"""

from __future__ import annotations

import re
import zlib
from itertools import pairwise
from pathlib import Path

import numpy as np

from awareness import NEEDS
from motor import KINDS
from read import fold
from voice import SEEN

ASKS = ("غيره", "أين", "فعل", "الآن", "بعد", "قبل", "حاجة")
ABOUT = ("", *SEEN, *KINDS, *(f"حاجة: {n}" for n in NEEDS))
CLUES, HIDDEN = 2048, 48
SURE = 0.8  # دونها يُترك الكلام لدماغ زبير
WEIGHTS = Path(__file__).with_name("asked.npz")


def clues(text: str) -> np.ndarray:
    """الجملة ← أرقام علاماتها: كل كلمة، وأجزاء حروفها، وكل كلمتين متجاورتين، والأولى والأخيرة، وعلامة السؤال."""
    words = [fold(w) for w in re.findall("[\u0621-\u0652\u0670]+", text)][:14]
    marks = {f"={w}" for w in words} | {f"{a} {b}" for a, b in pairwise(words)}
    for w in words:
        edged = f"<{w}>"
        marks |= {edged[i : i + n] for n in (3, 4) for i in range(len(edged) - n + 1)}
    if words:
        marks |= {f"^{words[0]}", f"{words[-1]}$", f"#{min(len(words), 6)}"}
    if re.search("[?؟]", text):
        marks.add("?")
    return np.array(sorted({zlib.crc32(m.encode()) % CLUES for m in marks}), np.int64)


def spread(texts: list[str]) -> np.ndarray:
    x = np.zeros((len(texts), CLUES), np.float32)
    for row, text in zip(x, texts, strict=True):
        row[clues(text)] = 1
    return x


def forward(p: dict[str, np.ndarray], x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h = np.tanh(x @ p["w1"] + p["b1"])
    return h, _odds(h @ p["wa"] + p["ba"]), _odds(h @ p["wt"] + p["bt"])


def _odds(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


class Asked:
    def __init__(self, p: dict[str, np.ndarray]) -> None:
        self.p = p

    @classmethod
    def load(cls, path: Path = WEIGHTS) -> Asked:
        with np.load(path, allow_pickle=False) as f:
            return cls({k: f[k] for k in f.files})

    def read(self, text: str) -> tuple[str, str, float]:
        """(ما المطلوب، عمّ، الثقة). وما شكّت فيه «غيره»."""
        _, ask, about = forward(self.p, spread([text]))
        a, t = int(ask[0].argmax()), int(about[0].argmax())
        sure = float(ask[0, a] * (about[0, t] if ASKS[a] in ("أين", "فعل", "حاجة") else 1))
        return (ASKS[a], ABOUT[t], sure) if a and sure >= SURE else (ASKS[0], "", sure)
