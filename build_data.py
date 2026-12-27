"""يبني data/<المحور>.npz. يُشغَّل على الحاسوب عند تغيير القواعد أو المصادر، لا في التدريب.

في كل ملف: x بشكل (N, X)، وy بشكل (N, Y)، وx_names، وy_names، وsource، وgroup بشكل (N,).
group يمنع التسرّب: صفوف المجموعة الواحدة (شخص أو يوم أو دراسة) لا تنقسم بين التدريب والاختبار.

    python build_data.py          القواعد وحدها، بلا شبكة
    python build_data.py --human  ومعها بيانات البشر والفئران (يحتاج requirements-data.txt، وينزّل نحو 330MB)
"""

from __future__ import annotations

import hashlib
import io
import re
import struct
import sys
import tarfile
import urllib.request
import zipfile
import zlib
from pathlib import Path

import numpy as np

from hippocampus import AROUND, CITY, DECISION, LIFE, PARTS
from nafs import EMOTIONS

DATA = Path(__file__).parent / "data"
RULE_ROWS = 4000


def pack(axis: str, source: str, x_names, y_names, x, y, group) -> dict[str, np.ndarray]:
    x, y = np.asarray(x, np.float32), np.asarray(y, np.float32)
    assert x.shape == (len(group), len(x_names)) and y.shape == (len(group), len(y_names)), axis
    assert np.isfinite(x).all() and np.isfinite(y).all(), axis
    print(f"{axis:12} {x.shape[0]:5} صف  {source}")
    return {
        "x": x,
        "y": y,
        "group": np.asarray(group, np.int32),
        "x_names": np.array(x_names),
        "y_names": np.array(y_names),
        "source": np.array(source),
    }


def write(axis: str, *table, **extra: np.ndarray) -> None:
    DATA.mkdir(exist_ok=True)
    np.savez_compressed(DATA / f"{axis}.npz", **pack(axis, *table), **extra)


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


# ————— عالم الحُصين —————
#
# لا بيانات بشر هنا لسبب لا يُحلّ بالبحث: «ماذا لو» لا يُقاس على إنسان، لأن أحدًا لم يعش السنة نفسها
# مرتين. فالعالم مصنوع، واتجاهات علاقاته ومقاديرها كلها اختيار معلن هنا، لا نتيجة دراسة.

LIVES, YEARS, CITIES = 1000, 10, 4000
YEAR = 1 / 4  # أقصى ما تقطعه سنة واحدة من المسافة إلى الطرف
VARY = 0.2  # اختلاف السنة عن عادة صاحبها وعن ظروف بيئته
LUCK = 0.02  # ما لا يفسره شيء، ولا تستطيع شبكة أن تتوقعه


def move(now, up, down):
    """up يقرّب من 1 وdown يقرّب من 0. الناتج بين 0 و1 ما دام up وdown بينهما."""
    return now + YEAR * (up * (1 - now) - down * now)


def year(
    health, money, ties, skill, content, study, work, social, care, risk, economy, support, illness
):  # بترتيب LIFE ثم DECISION ثم AROUND
    good = (health + money + ties) / 3
    return (
        move(health, care, (illness + work * (1 - care)) / 2),  # الإرهاق عمل بلا عناية
        move(money, either(work * (skill + economy) / 2, risk * economy), risk * (1 - economy)),
        move(ties, social * (1 + support) / 2, work * (1 - social)),
        move(skill, study * (1 + health) / 2, (1 - study) * (1 - work)),  # ما لا يُتعلَّم ولا يُستعمل يضعف
        move(content, good, 1 - good),
    )


def live(state, decision, around, luck) -> np.ndarray:
    """سنة واحدة كما تقع فعلًا: (N, 5)."""
    return np.clip(np.stack(year(*np.hstack([state, decision, around]).T), 1) + luck, 0, 1)


def lives(n: int, years: int, rng: np.random.Generator) -> tuple[np.ndarray, ...]:
    """n حياة لأشخاص لكل منهم عادات وبيئة: الحال (n, years+1, 5)، والقرارات والظروف والحظ (n, years, ·)."""

    def around_a_habit(k: int) -> np.ndarray:
        return np.clip(rng.random((n, 1, k)) + rng.normal(0, VARY, (n, years, k)), 0, 1)

    states, decisions, around = (
        [rng.random((n, len(LIFE)))],
        *map(around_a_habit, (len(DECISION), len(AROUND))),
    )
    luck = rng.normal(0, LUCK, (n, years, len(LIFE)))
    for t in range(years):
        states.append(live(states[-1], decisions[:, t], around[:, t], luck[:, t]))
    return np.stack(states, 1), decisions, around, luck


def city(people, towers, parks, transit, sea, hills):  # بترتيب PARTS
    crowd = people * (1 - (towers + transit) / 4)
    return (
        crowd,
        (1 + towers) / 2 * (1 - (parks + sea) / 4),
        either(crowd, people * (1 - transit) / 2),
        either(sea, hills, parks) * (1 - towers / 2),  # الأبراج تحجب المنظر
        (transit + parks) / 2 * (1 - hills / 2),
    )


def cities(n: int, rng: np.random.Generator, unbuilt: bool) -> tuple[np.ndarray, np.ndarray]:
    """المدينة التي لم تُبنَ: أبراج كثيرة على البحر. كل جزء منها مألوف، واجتماعهما لم يقع في التدريب قط."""
    parts = rng.random((8 * n, len(PARTS)))
    both = (parts[:, PARTS.index("أبراج")] > 0.5) & (parts[:, PARTS.index("بحر")] > 0.5)
    parts = parts[both == unbuilt][:n]
    assert len(parts) == n
    luck = rng.normal(0, LUCK, (n, len(CITY)))
    return parts, np.clip(np.stack(city(*parts.T), 1) + luck, 0, 1)


def build_hippocampus() -> None:
    rng = np.random.default_rng(100)
    states, decisions, around, _ = lives(LIVES, YEARS, rng)
    x = np.concatenate([states[:, :-1], decisions, around], 2).reshape(LIVES * YEARS, -1)
    tables = {
        "year": (
            f"عالم مصنوع: {LIVES} حياة في {YEARS} سنوات",
            (*LIFE, *DECISION, *AROUND),
            [f"{v} بعد سنة" for v in LIFE],
            x,
            states[:, 1:].reshape(len(x), -1),
            np.repeat(np.arange(LIVES), YEARS),  # حياة الشخص الواحد لا تنقسم
        ),
        "city": (
            f"عالم مصنوع: {CITIES} مدينة ليس فيها أبراج كثيرة على البحر",
            PARTS,
            CITY,
            *cities(CITIES, rng, unbuilt=False),
            np.arange(CITIES),
        ),
    }
    np.savez_compressed(
        DATA / "hippocampus.npz",
        **{f"{name}_{k}": v for name, table in tables.items() for k, v in pack(name, *table).items()},
    )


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


# ————— مراكز المشاعر في الدماغ: بشر وفئران —————

GTEX = "https://storage.googleapis.com/adult-gtex/bulk-gex/v10/rna-seq/tpms-by-tissue/gene_tpm_v10_brain_{}.gct.gz"
RECOUNT = "https://recount-opendata.s3.amazonaws.com/recount3/release/mouse/"
#: المركز ووظيفته من الدراسة، ثم ملفه عند البشر، ثم اسمه في وصف عينات الفئران
CENTRES = {
    "اللوزة: الخوف والأهمية العاطفية": ("amygdala", r"amygdal"),
    "الوطاء: وظائف الجسم والدوافع": ("hypothalamus", r"hypothalam"),
    "الحصين: الذاكرة والسياق": ("hippocampus", r"hippocamp"),
    "الحزامية: الألم والسلوك": ("anterior_cingulate_cortex_ba24", r"cingulate|\bacc\b"),
}
#: من recount3، بالوصف لا بالنتيجة: دراسات النسيج الكامل التي فيها مركزان من الأربعة فأكثر، ومعها
#: SRP057486 لندرة الحزامية. خارجها SRP071868 (خلايا مفرزة) وSRP053401 (الوطاء فيها مخلوط بالمهاد).
#: جُرّبت 8 دراسات أخرى للوزة وحدها، فلم ترفع الدقة وأضعفت الحزامية.
MOUSE_STUDIES = (
    *("SRP020526", "SRP057486", "SRP060648", "SRP062829", "SRP066127", "SRP073396", "SRP075473", "SRP102003"),
    *("SRP102009", "SRP105434", "SRP132477", "SRP148574", "SRP181125", "SRP181622", "SRP316599"),
)
#: كيمياء المشاعر: النواقل العصبية والببتيدات وهرمونات التوتر ومستقبلاتها وما يصنعها وينقلها.
#: اختيرت بالوظيفة قبل أي تدريب، لا بقدرتها على التمييز، وإلا ارتفعت الدقة كذبًا.
EMOTION_GENES = re.compile(
    r"HTR\d\w*|DRD\d|ADRA\d\w|ADRB\d|HRH\d|CHRM\d|CHRN[A-E]\d*|GABR[A-Z]\d?|GABBR\d|GLRA\d|GLRB|GRIA\d|GRIK\d"
    r"|GRIN\d\w|GRM\d|OPR[A-Z]\d|PENK|PDYN|POMC|PNOC|OXT|OXTR|AVP|AVPR\d\w|CRH|CRHR\d|CRHBP|UCN\d?|TRH|TRHR|GHRH"
    r"|SST|SSTR\d|NPY|NPY\dR|AGRP|CARTPT|GAL|GALR\d|CCK|CCK[AB]R|TAC\d|TACR\d|VIP|VIPR\d|ADCYAP1|ADCYAP1R1|NTS"
    r"|NTSR\d|HCRT|HCRTR\d|PMCH|MCHR1|NMU|NMB|NMBR|GRP|GRPR|KISS1|GNRH1|CNR\d|FAAH|MGLL|DAGLA|TH|TPH\d|DDC|DBH"
    r"|PNMT|HDC|CHAT|ACHE|GAD\d|SLC6A\d+|SLC17A[678]|SLC18A\d|SLC32A1|MAOA|MAOB|COMT|NR3C1|NR3C2|FKBP5|HSD11B1"
    r"|ESR1|ESR2|PGR|AR|BDNF|NTRK2|MC[1-5]R|LEPR|GHSR|INSR|PRLR|THRA|THRB"
)


def build_brain() -> None:
    import pandas as pd

    def table(url: str, **how) -> pd.DataFrame:
        with urllib.request.urlopen(url, timeout=300) as r:
            return pd.read_csv(io.BytesIO(r.read()), sep="\t", compression="gzip", low_memory=False, **how)

    # الجين نفسه في النوعين: الاسم نفسه، بحروف كبيرة عند الإنسان وصغيرة عند الفأر
    gtf = table(RECOUNT + "annotations/gene_sums/mouse.gene_sums.M023.gtf.gz", header=None)
    gtf = gtf[(gtf[2] == "gene") & gtf[8].str.contains('gene_type "protein_coding"')]
    known = pd.DataFrame({k: gtf[8].str.extract(f'{k} "([^"]+)"')[0] for k in ("gene_id", "gene_name")})
    known["length"], known["gene_name"] = gtf[5].astype(float), known["gene_name"].str.upper()
    known = known[known["gene_name"].str.fullmatch(EMOTION_GENES)].drop_duplicates("gene_name", keep=False)

    parts, centre, owner = [], [], []  # (جين × عينة)، ورقم المركز لكل عينة، وصاحبها: متبرع أو دراسة
    for i, (tissue, _) in enumerate(CENTRES.values()):
        d = table(GTEX.format(tissue), skiprows=2).drop(columns="Name")
        d = d[d["Description"].isin(known["gene_name"])].drop_duplicates("Description", keep=False)
        parts.append(d.set_index("Description"))
        centre += [i] * parts[-1].shape[1]
        owner += ["-".join(c.split("-")[:2]) for c in parts[-1].columns]
    people, humans = len(set(owner)), len(owner)

    for study in MOUSE_STUDIES:
        folder = f"{RECOUNT}data_sources/sra/{{}}/{study[-2:]}/{study}/"
        meta = table(folder.format("metadata") + f"sra.sra.{study}.MD.gz", dtype=str, quoting=3).fillna("")
        about = meta[["sample_attributes", "sample_title", "experiment_title", "sample_name"]].agg(
            " | ".join, axis=1
        )
        named = np.column_stack([about.str.lower().str.contains(word) for _, word in CENTRES.values()])
        meta = meta.assign(centre=named.argmax(1))[named.sum(1) == 1].set_index("external_id")
        sums = table(folder.format("gene_sums") + f"sra.gene_sums.{study}.M023.gz", skiprows=2, index_col=0)
        meta = meta.loc[meta.index.intersection(sums.columns)]
        # تُجمع قراءات العينة الواحدة، وتُقسم على طول الجين لتصير بوحدة بيانات البشر
        d = sums.loc[known["gene_id"], meta.index].T.groupby(meta["sample_acc"]).sum().T
        parts.append(d.div(known["length"].to_numpy(), axis=0).set_axis(known["gene_name"], axis=0))
        centre += list(meta.groupby("sample_acc")["centre"].first()[d.columns])
        owner += [study] * d.shape[1]

    both = pd.concat(parts, axis=1, join="inner").sort_index()
    x = both.to_numpy(float).T  # (N, G)
    write(
        "brain",
        f"بشر وفئران: GTEx v10، {humans} عينة من {people} متبرعًا، وrecount3، "
        f"{len(x) - humans} عينة من {len(MOUSE_STUDIES)} دراسة",
        both.index.to_list(),
        list(CENTRES),
        np.log2(x / x.sum(1, keepdims=True) * 1e4 + 1),  # نصيب كل جين، فلا يهم عمق القراءة
        np.eye(len(CENTRES))[centre],
        np.unique(owner, return_inverse=True)[1],
        animal=np.arange(len(x)) >= humans,
    )


def main() -> None:
    build_rules()
    build_hippocampus()
    if "--human" in sys.argv[1:]:
        psych = r_datasets("psychTools")
        build_personality(psych)
        build_emotion(psych)
        build_resilience(r_datasets("mgm"))
        build_brain()


if __name__ == "__main__":
    main()
