"""يبني data/language.npz من قاموس «الراموز» (arramooz). يُشغَّل عند تغيير المصدر، لا في التدريب.

كل الإجابات من القاموس: جذر كل كلمة، ونوعها، والفعل الذي اشتُقت منه. لا قاعدة صرف مكتوبة هنا.

    فيرنيكه: heard (N, SLOTS, 2) ← root (N, ROOT) وconcept (N,)
    بروكا:   verb (M, SLOTS, 2) وwanted (M,) ← said (M, SLOTS, 2)

الكلمة التي لها أكثر من تحليل، أو أكثر من صيغة، لها أكثر من صف. وheard_group وverb_group تجمعان كل
ما يشترك في جذر أو في كلمة، فلا يظهر جذر في التدريب والاختبار معًا.
"""

from __future__ import annotations

import hashlib
import io
import re
import sqlite3
import urllib.request
import zipfile
from collections import Counter

import numpy as np

from language import CONCEPTS, END, LETTERS, NOUN, ROOT, VERB, Sounds, encode, is_bare, sounds
from train import DATA

URL = (
    "https://files.pythonhosted.org/packages/21/d4/9794baabccc4ad00c1b63571f66c041709963b57b595a3cb441789138758/"
    "arramooz_pysqlite-0.4.2-py3-none-any.whl"
)
SHA = "9c7234e1822908963e6539ac97aa6dd31f21583e5550d5cfe5d9ac1726b08ef6"
KINDS = {"فاعل:اسم فاعل": "فاعل", "مفعول:اسم مفعول": "مفعول", "مصدر:مصدر": "مصدر"}


def dictionary() -> sqlite3.Connection:
    with urllib.request.urlopen(URL, timeout=120) as r:
        blob = r.read()
    if hashlib.sha256(blob).hexdigest() != SHA:
        raise ValueError("بصمة القاموس لا تطابق المتوقعة")
    db = sqlite3.connect(":memory:")
    db.deserialize(zipfile.ZipFile(io.BytesIO(blob)).read("arramooz/data/arabicdictionary.sqlite"))
    return db


def options(cell: str | None) -> list[str]:
    """القاموس يفصل البدائل بفاصلة، ويلحق المضارع أحيانًا بعد شرطة: «حَارَ-يَحَارُ»."""
    return [part.split("-")[0] for part in re.split("[;،]", (cell or "").replace("\xa0", "")) if part]


def roots(cell: str | None) -> list[str]:
    same = str.maketrans({**dict.fromkeys("أإؤئ", "ء"), "\u064b": None})
    found = [r.translate(same) for r in options(cell)]
    return [r for r in found if 3 <= len(r) <= ROOT and set(r) <= set(LETTERS) - set("اة")]


class Groups:
    """يضم كل ما اتصل بعضه ببعض في مجموعة واحدة."""

    def __init__(self) -> None:
        self.parent: dict = {}

    def find(self, a):
        while self.parent.setdefault(a, a) != a:
            self.parent[a] = a = self.parent[self.parent[a]]
        return a

    def join(self, a, b) -> None:
        self.parent[self.find(a)] = self.find(b)


def main() -> None:
    db, groups, dropped = dictionary(), Groups(), Counter()
    heard: set[tuple[Sounds, str, int]] = set()
    said: set[tuple[Sounds, int, Sounds]] = set()

    def hear(text: str) -> Sounds | None:
        try:
            return sounds(text)
        except ValueError:
            dropped["تشكيل ناقص أو كلمة طويلة"] += 1
            return None

    entries = [(v, r, VERB, None) for v, r in db.execute("SELECT vocalized, root FROM verbs")]
    nouns = db.execute("SELECT vocalized, root, wordtype, original FROM nouns WHERE number = 'مفرد'")
    entries += [(v.rstrip("\u064e"), r, CONCEPTS.index(KINDS[k]), o) for v, r, k, o in nouns if k in KINDS]
    for text, root_cell, concept, origin in entries:
        word, its_roots = hear(text), roots(root_cell)
        if word is None:
            continue
        if not its_roots:
            dropped["جذر ليس ثلاثيًا ولا رباعيًا"] += 1
            continue
        for root in its_roots:
            heard.add((word, root, concept))
            groups.join(root, word)
        for verb in map(hear, options(origin)):
            if verb is None:
                continue
            groups.join(its_roots[0], verb)
            if concept == NOUN and is_bare(verb):
                dropped["مصدر ثلاثي سماعي (لبروكا وحدها)"] += 1
            else:
                said.add((verb, concept, word))

    rows, pairs = sorted(heard), sorted(said)
    number: dict = {}
    group = lambda words: np.array([number.setdefault(groups.find(w), len(number)) for w in words], np.int32)
    pad = lambda root: [LETTERS.index(c) for c in root] + [END] * (ROOT - len(root))
    np.savez_compressed(
        DATA / "language.npz",
        heard=np.stack([encode(w) for w, _, _ in rows]),
        root=np.array([pad(r) for _, r, _ in rows], np.int8),
        concept=np.array([c for _, _, c in rows], np.int8),
        heard_group=group([w for w, _, _ in rows]),
        verb=np.stack([encode(v) for v, _, _ in pairs]),
        wanted=np.array([c for _, c, _ in pairs], np.int8),
        said=np.stack([encode(w) for _, _, w in pairs]),
        verb_group=group([v for v, _, _ in pairs]),
        source=np.array("بشر: قاموس الراموز arramooz 0.4.2"),
    )
    print(
        f"فيرنيكه {len(rows)} صف، بروكا {len(pairs)} صف، {len(number)} مجموعة جذور. المتروك: {dict(dropped)}"
    )


if __name__ == "__main__":
    main()
