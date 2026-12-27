"""يبني data/<المحور>.npz. يُشغَّل على الحاسوب عند تغيير القواعد أو المصادر، لا في التدريب.

في كل ملف: x بشكل (N, X)، وy بشكل (N, Y)، وx_names، وy_names، وsource، وgroup بشكل (N,).
group يمنع التسرّب: صفوف المجموعة الواحدة (شخص أو يوم) لا تنقسم بين التدريب والاختبار.

    python build_data.py          القواعد وحدها، بلا شبكة
    python build_data.py --human  ومعها بيانات البشر من conda-forge (يحتاج requirements-data.txt)
"""

from __future__ import annotations

import hashlib
import io
import struct
import sys
import tarfile
import urllib.request
import zipfile
import zlib
from pathlib import Path

import numpy as np

from nafs import EMOTIONS

DATA = Path(__file__).parent / "data"
RULE_ROWS = 4000


def write(axis: str, source: str, x_names, y_names, x, y, group) -> None:
    x, y = np.asarray(x, np.float32), np.asarray(y, np.float32)
    assert x.shape == (len(group), len(x_names)) and y.shape == (len(group), len(y_names)), axis
    assert np.isfinite(x).all() and np.isfinite(y).all(), axis
    DATA.mkdir(exist_ok=True)
    np.savez_compressed(
        DATA / f"{axis}.npz",
        x=x,
        y=y,
        group=np.asarray(group, np.int32),
        x_names=np.array(x_names),
        y_names=np.array(y_names),
        source=np.array(source),
    )
    print(f"{axis:12} {x.shape[0]:5} صف  {source}")


# ————— قواعد الدراسة —————
#
# الدراسة تذكر اتجاه كل علاقة ولا تذكر قوتها. لذلك كل العوامل بوزن متساوٍ، و«يخفف» تعني حتى
# النصف لا الإلغاء. الاتجاهات من الدراسة، والمقادير اختيار معلن هنا.


def either(*ps: np.ndarray) -> np.ndarray:
    """يكفي واحد منها، واجتماعها أشد، والناتج لا يتجاوز 1."""
    return 1 - np.prod([1 - p for p in ps], axis=0)


def thinking(loss, threat, criticism, pleasant, ambiguity, belief, sensitivity):
    """الجزء 3: التفسير يتوسط بين الحدث والشعور، والمعتقد الجامد يملأ الغموض بما يؤكده."""
    return (
        either(loss, criticism * (1 + belief) / 2),
        either(threat, ambiguity * belief, ambiguity * sensitivity),  # التهويل، والجزء 7: توقع الخطر
        pleasant * (1 - belief / 2),  # التصفية السلبية
    )


def regulation(sleep_loss, reappraisal, support, suppression):
    """الجزءان 2 و5: قلة النوم تُضعف التنظيم، والكبت يخفي الشعور ولا يزيله."""
    left = 1 - (reappraisal + support) / 2 * (1 - sleep_loss / 2) / 2
    return left, left * (1 - suppression)


def experience(past_pain, reminder, safety, support):
    """الجزء 7: الخبرة المؤلمة تزيد الحذر عند ما يشبهها، والأمان والدعم يخففان الأثر."""
    return (past_pain * reminder * (1 - (safety + support) / 4),)


def motivation(meaning, resources, feedback, values_fit, conflict):
    """الجزء 8: الاستمرار مزيج من المعنى والظروف والتغذية الراجعة، وتعارض القيم أو تزاحمها توتر."""
    return (meaning + resources + feedback) / 3, (1 - values_fit + conflict) / 2


def defence(self_threat, awareness, rigidity):
    """الجزء 8: الدفاع يريح مؤقتًا، ويقلّله الوعي، وكلفته من جموده."""
    relief = self_threat * (1 - awareness / 2)
    return relief, relief * rigidity


RULES = {
    "thinking": (
        thinking,
        ("فقد", "تهديد", "نقد", "حدث سار", "غموض", "معتقد سلبي", "حساسية"),
        ("أسى مُدرَك", "تهديد مُدرَك", "سرور مُدرَك"),
    ),
    "regulation": (
        regulation,
        ("قلة النوم", "إعادة التقييم", "مساندة", "كبت"),
        ("المتبقي", "الظاهر"),
    ),
    "experience": (experience, ("ماضٍ مؤلم", "تشابه", "أمان", "مساندة"), ("حساسية",)),
    "motivation": (
        motivation,
        ("معنى", "موارد", "تغذية راجعة", "اتساق القيم", "تزاحم"),
        ("إقبال", "توتر القيم"),
    ),
    "defence": (defence, ("تهديد الذات", "وعي بالذات", "جمود الدفاع"), ("راحة مؤقتة", "كلفة لاحقة")),
}


def build_rules() -> None:
    for i, (axis, (rule, x_names, y_names)) in enumerate(RULES.items()):
        x = np.random.default_rng(i).random((RULE_ROWS, len(x_names)))
        write(axis, "قواعد الدراسة", x_names, y_names, x, np.stack(rule(*x.T), 1), np.arange(RULE_ROWS))


# ————— بيانات البشر —————

CONDA = "https://conda.anaconda.org/conda-forge/noarch/"
PACKAGES = {
    "psychTools": (
        "r-psychtools-2.6.4-r45hacb3a79_1.conda",
        "3ddbb979f7ebebf80eb3119325293bcd469575a62b414aa29e3c4aaa6e80e492",
    ),
    "mgm": (
        "r-mgm-1.2_15-r46hacb3a79_2.conda",
        "ebf8bd635b5f2f3e97a9bb16f8322f95b353ad8e41085f6a1f71b2f70b26a8d9",
    ),
}


def r_datasets(package: str):
    """ينزّل حزمة R ويعيد دالة تقرأ أي جدول فيها باسمه."""
    import rdata
    import zstandard

    name, sha = PACKAGES[package]
    with urllib.request.urlopen(CONDA + name, timeout=120) as r:
        blob = r.read()
    if hashlib.sha256(blob).hexdigest() != sha:
        raise ValueError(f"بصمة {name} لا تطابق المتوقعة")
    outer = zipfile.ZipFile(io.BytesIO(blob))
    inner = next(n for n in outer.namelist() if n.startswith("pkg-"))
    raw = zstandard.ZstdDecompressor().stream_reader(io.BytesIO(outer.read(inner))).read()
    base = f"lib/R/library/{package}/data/Rdata"
    with tarfile.open(fileobj=io.BytesIO(raw)) as tar:
        rdb, rdx = (tar.extractfile(f"{base}.{ext}").read() for ext in ("rdb", "rdx"))

    def parse(b: bytes):
        return rdata.conversion.convert(rdata.parser.parse_data(b))

    index = parse(rdx)["variables"]

    def get(table: str):
        offset, length = (int(v) for v in index[table])
        chunk = rdb[offset : offset + length]
        data = zlib.decompress(chunk[4:])  # أول 4 بايت: الطول بعد فك الضغط
        assert len(data) == struct.unpack(">I", chunk[:4])[0], table
        return parse(data)

    return get


def zscore(a: np.ndarray) -> np.ndarray:
    return (a - a.mean(axis=0)) / a.std(axis=0)


#: أسئلة SPI التي تصف المعتاد في كل شعور. «-» سؤال معكوس. بترتيب EMOTIONS.
SPI_USUAL = (
    ("q_2765", "q_820", "q_1371"),  # راضٍ عن حياتي، مرتاح مع نفسي، أحب الحياة
    ("q_578", "q_811"),  # لا أحب نفسي، أشعر بانعدام القيمة أو الأمل
    ("q_1505", "q_808"),  # أفزع بسهولة، أخشى الأسوأ
    ("q_952", "q_1357", "-q_1683", "-q_1585", "-q_176"),  # أغضب بسهولة، أفقد أعصابي
    ("q_4252", "q_1989", "q_4249"),  # كثير القلق، أقلق من الأشياء، عصبي
)
#: العصابية هنا من أسئلة تقلّب الانفعال وحدها. مقياسها الكامل يحوي أسئلة القلق والغضب أعلاه، ولو
#: دخلت في الجهتين لتنبأ السؤال بنفسه وارتفع R² كذبًا.
SPI_NEUROTICISM = ("q_979", "q_793", "-q_797", "-q_1840", "-q_174")


def build_personality(psych) -> None:
    d = psych("spi")
    keys = {str(k): [str(q) for q in np.asarray(v).ravel()] for k, v in psych("spi.keys").items()}

    def scale(items) -> np.ndarray:
        # الإجابات من 1 إلى 6، فمعكوس q هو 7 - q
        return np.mean([7 - d[q[1:]] if q[0] == "-" else d[q] for q in items], axis=0)

    traits = (keys["Open"], keys["Consc"], keys["Extra"], keys["Agree"], SPI_NEUROTICISM)
    asked = {q.lstrip("-") for t in traits for q in t}
    assert not asked & {q.lstrip("-") for u in SPI_USUAL for q in u}, "سؤال في المدخل والهدف معًا"
    write(
        "personality",
        f"بشر: psychTools spi، {len(d)} شخص",
        ("انفتاح", "يقظة الضمير", "انبساط", "طيبة", "عصابية"),
        [f"المعتاد: {e}" for e in EMOTIONS],
        zscore(np.column_stack([scale(t) for t in traits])),
        zscore(np.column_stack([scale(u) for u in SPI_USUAL])),
        np.arange(len(d)),
    )


#: كل شعور متوسط كلمتين أو أكثر من استبيان MSQ، لتقليل ضجيج الكلمة الواحدة. بترتيب EMOTIONS.
MSQ_ITEMS = (
    ("happy", "pleased", "delighted"),
    ("sad", "blue", "unhappy"),
    ("afraid", "scared", "fearful"),
    ("angry", "hostile", "irritable"),
    ("tense", "nervous", "jittery"),
)
#: الأفلام: 1 وثائقي عن معسكرات الاعتقال، 2 فيلم رعب، 3 طبيعة (محايد)، 4 كوميديا
FILM_AS_EVENT = {1: (1, 0, 0), 2: (0, 1, 0), 3: (0, 0, 0), 4: (0, 0, 1)}


def build_emotion(psych) -> None:
    d = psych("msqR")
    d = d[d["film"].notna()]
    d = d.assign(id=d["id"].astype(str), study=d["study"].astype(str))
    for name, items in zip(EMOTIONS, MSQ_ITEMS, strict=True):
        d[name] = d[list(items)].mean(axis=1)
    before, after = (d[d["time"] == t].set_index(["study", "id"]) for t in (1, 2))
    both = before.join(after[list(EMOTIONS)], rsuffix=" بعد", how="inner", validate="one_to_one")
    later = [f"{e} بعد" for e in EMOTIONS]
    both = both.dropna(subset=[*EMOTIONS, *later, "Extraversion", "Neuroticism"])
    pre, post = both[list(EMOTIONS)].to_numpy(float), both[later].to_numpy(float)
    mean, std = pre.mean(axis=0), pre.std(axis=0)  # وحدة واحدة لما قبل ولما بعد
    traits = zscore(both[["Extraversion", "Neuroticism"]].to_numpy(float))
    event = np.array([FILM_AS_EVENT[int(f)] for f in both["film"]], float)
    write(
        "emotion",
        f"بشر: psychTools msqR، {len(both)} شخصًا قبل فيلم وبعده",
        ("أسى", "تهديد", "سرور", "انبساط", "عصابية", *(f"{e} قبل" for e in EMOTIONS)),
        later,
        np.hstack([event, traits, (pre - mean) / std]),
        (post - mean) / std,
        np.arange(len(both)),
    )


def build_resilience(mgm) -> None:
    s = mgm("symptom_data")
    col = {str(n): i for i, n in enumerate(np.asarray(s["colnames"]).ravel())}
    d = np.asarray(s["data"], float)
    mood = zscore(
        np.stack(
            [
                d[:, col["Cheerful"]],
                d[:, col["Down"]],
                d[:, col["Anxious"]],
                d[:, col["Irritated"]],
                (d[:, col["Restless"]] + d[:, col["Agitated"]]) / 2,
            ],
            axis=1,
        )
    )
    event, company, tired = (zscore(d[:, col[c]]) for c in ("Pleasant", "Company pleasant", "Tired"))
    time = s["data_time"]
    day = time["date"].astype(str).to_numpy()
    hour = np.array([int(t[:2]) + int(t[3:5]) / 60 for t in time["beeptime"].astype(str)])
    gap = hour[1:] - hour[:-1]
    ok = (day[1:] == day[:-1]) & (gap > 0) & (gap <= 6)  # داخل اليوم نفسه: النوم فاصل من نوع آخر
    now, nxt = np.flatnonzero(ok), np.flatnonzero(ok) + 1
    write(
        "resilience",
        f"بشر: mgm symptom_data، شخص واحد و{len(now)} انتقالًا بين قياسين",
        (*(f"{e} قبل" for e in EMOTIONS), "حدث سار", "صحبة مريحة", "تعب", "ساعات"),
        [f"{e} بعد" for e in EMOTIONS],
        # الحدث والصحبة يُسأل عنهما في القياس التالي، وهما يصفان ما جرى بين القياسين
        np.column_stack([mood[now], event[nxt], company[nxt], tired[now], gap[ok]]),
        mood[nxt],
        np.unique(day, return_inverse=True)[1][now],
    )


def main() -> None:
    build_rules()
    if "--human" in sys.argv[1:]:
        psych = r_datasets("psychTools")
        build_personality(psych)
        build_emotion(psych)
        build_resilience(r_datasets("mgm"))


if __name__ == "__main__":
    main()
