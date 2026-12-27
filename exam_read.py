"""امتحان القراءة على الصحف: كلمات كتبها صحفيون ومحررون، وأجوبتها كتبها لغويون (UD Arabic-PUD، CC BY-SA 3.0).

    python exam_read.py <dev|test> [أوزان]

لم يُدرَّب على شيء منها. الجمل التي رقمها من مضاعفات الخمسة للتطوير (dev)، والباقي للامتحان الأخير (test).
الكلمة كما كُتبت، ولواصقها معها («وبمكتبتها»)، وفيها كلمة واحدة لها معنى: اسم أو صفة أو فعل. وأسماء الأعلام لا تُحسب.
"""

from __future__ import annotations

import hashlib
import re
import sys
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np

import read as rd
from build_read import analyses, heard
from read import END, KINDS, LETTERS, VOWELS, fold, look
from train_read import held_out, load

URL = "https://raw.githubusercontent.com/UniversalDependencies/UD_Arabic-PUD/c606299bc9eb8baa6c61c8dd3efc9a0fbf73aa87/ar_pud-ud-test.conllu"
SHA = "befc6dd18b5b8803644ae8208e2e5f52c0957a36437627c05110914ec42281a3"
CONTENT, GLUED = {"NOUN": 0, "ADJ": 1, "VERB": 2}, {"ADP", "PRON", "PART", "CCONJ", "DET", "SCONJ", "AUX"}


def bank() -> list[str]:
    path = Path(__file__).parent / "childhood" / "pud.conllu"  # خارج git
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(urllib.request.urlopen(URL, timeout=120).read())
    blob = path.read_bytes()
    if hashlib.sha256(blob).hexdigest() != SHA:
        raise ValueError("بصمة المصدر لا تطابق المتوقعة")
    return blob.decode("utf-8").strip().split("\n\n")


def words(part: str):
    """(الكلمة كما كُتبت، نوعها، أصلها بالأصوات أو None، رقم الجملة)."""
    dropped = Counter()
    for number, block in enumerate(bank()):
        if (number % 5 == 0) != (part == "dev"):
            continue
        run = []
        for line in [x for x in block.split("\n") if re.match(r"\d+\t", x)]:
            c = line.split("\t")
            run.append(c)
            if "SpaceAfter=No" in c[9]:
                continue
            token, run = [r for r in run if r[3] not in ("PUNCT", "SYM")], []
            inside = [r for r in token if r[3] in CONTENT]
            if len(inside) != 1 or any(r[3] not in CONTENT and r[3] not in GLUED for r in token):
                continue
            text, (core,) = "".join(r[1] for r in token), inside
            try:
                look(text)
            except ValueError:
                dropped["ليست كلمة عربية"] += 1
                continue
            lemma = re.search(r"LId=([^|]+)", core[9])
            try:
                said = heard(re.sub(r"[-_].*", "", lemma[1])) if lemma else None
            except (ValueError, IndexError):
                said = None
            yield text, CONTENT[core[3]], said, number


def spread(right: np.ndarray, sentence: np.ndarray) -> str:
    """النسبة ومجال 95% بإعادة سحب الجمل لا الكلمات: كلمات الجملة الواحدة ليست مستقلة."""
    rng, ids = np.random.default_rng(0), np.unique(sentence, return_inverse=True)[1]
    good, all_ = np.bincount(ids, right), np.bincount(ids)
    pick = rng.integers(0, len(all_), (2000, len(all_)))
    low, high = np.quantile(good[pick].sum(1) / all_[pick].sum(1), (0.025, 0.975))
    return f"{right.mean():.1%} ({low:.1%}–{high:.1%})"


def dictionary(whole: bool = True):
    """الخصم: قاموس فيه كل ما دُرّبت عليه الشبكة، ومعه قواعد اللواصق مكتوبة باليد، ويجيب بأكثر الأصول تكرارًا."""
    d = load()
    if not whole:
        out = held_out(d)
        d = {k: v[~out] for k, v in d.items()}
    text = ["".join(rd.SEEN[c] for c in w if c != rd.BLANK) for w in d["seen"]]
    said = [tuple((LETTERS[c], VOWELS[v]) for c, v in zip(a, b, strict=True) if c != END) for a, b in zip(d["letters"], d["vowels"], strict=True)]
    common, forms, items, real = Counter(), {}, [], {}
    for w, s, k, f, n in zip(text, said, d["kind"].tolist(), d["flags"].tolist(), d["weight"].tolist(), strict=True):
        if f & 8:
            common[s, k] += n
            real.setdefault(w, Counter())[s, k] += n
        else:
            forms.setdefault(w, []).append(len(items))
            items.append(((w, s, k), (f, n)))

    def answer(word: str) -> list[tuple[int, rd.Sounds, float]]:
        word = fold(word)
        found = real.get(word) or Counter()
        if not found:
            for i, _ in analyses(word, forms, items):
                (_, s, k), (_, n) = items[i]
                found[s, k] = max(found[s, k], n * (common[s, k] + 0.1))
        total = sum(found.values())
        return [(k, s, n / total) for (s, k), n in found.most_common(8)]

    return answer


def marks(got: list, kind: np.ndarray, said: tuple) -> dict[str, np.ndarray]:
    odds = np.array([[sum(p for k, _, p in g if k == j) for j in range(len(KINDS))] for g in got])
    return {
        "verb": odds.argmax(1) == rd.VERB,
        "first": np.array([bool(g) and g[0][1] == s for g, s in zip(got, said, strict=True)]),
        "three": np.array([any(r[1] == s for r in g[:3]) for g, s in zip(got, said, strict=True)]),
    }


def main(part: str, weights: str = "read.npz") -> None:
    asked = list(words(part))
    text, kind, said, number = zip(*asked, strict=True)
    kind, number = np.array(kind), np.array(number)
    reader = rd.Reader.load(Path(__file__).parent / "weights" / weights)
    seen = np.stack([look(w) for w in text])
    got = [r for i in range(0, len(seen), 500) for r in reader.readings(seen[i : i + 500])]  # دفعات، فلا تمتلئ الذاكرة
    has = np.array([s is not None for s in said])
    truth, (verb, first, three) = kind == rd.VERB, marks(got, kind, said).values()
    print(f"{len(text)} كلمة من {len(set(number))} جملة، ولأصل {has.sum()} منها جواب مكتوب")
    print("أهي فعل أم لا:", spread(verb == truth, number), f"| الأفعال {verb[truth].mean():.1%}، وغيرها {(~verb)[~truth].mean():.1%}")
    print("الأصل مشكولًا، أول قراءة:", spread(first[has], number[has]), "| في أول ثلاث:", spread(three[has], number[has]))
    for j, name in enumerate(KINDS[: rd.TOOL]):
        mine = has & (kind == j)
        print("   ", name, f"{first[mine].mean():.1%} / {three[mine].mean():.1%}  ن={mine.sum()}")
    # النموذج الذي حُجبت عنه أصول يُقابله قاموس حُجبت عنه الأصول نفسها
    table = dictionary(whole="new" not in weights)
    d_verb, d_first, d_three = marks([table(w) for w in text], kind, said).values()
    print("القاموس بقواعد اللواصق: فعل أم لا", spread(d_verb == truth, number), "| أول", spread(d_first[has], number[has]), "| ثلاث", spread(d_three[has], number[has]))
    print("الشبكة ناقص القاموس: أول", spread(first[has] * 1.0 - d_first[has], number[has]), "| ثلاث", spread(three[has] * 1.0 - d_three[has], number[has]))
    wrong = [(w, KINDS[k], rd.write(s) if s else None, [(KINDS[a], rd.spell(a, b), round(p, 2)) for a, b, p in g[:3]]) for w, k, s, g, f in zip(text, kind, said, got, first) if not f and s]
    for i in np.random.default_rng(0).choice(len(wrong), min(14, len(wrong)), replace=False):
        print("  خطأ:", wrong[i])


if __name__ == "__main__":
    main(*sys.argv[1:])
