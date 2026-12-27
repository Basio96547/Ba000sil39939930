"""يجمع التطبيق في app/build/: صفحته، وبايثون للمتصفح، وكود المخ وأوزانه، وعالم زبير.

    python app/build.py ../zubair          app/build/www، ويُفتح من أي خادم محلي
    python app/build.py ../zubair --cdn    مثله، وبايثون من jsdelivr بدل نسخة مرفقة
    python app/build.py ../zubair --apk    ومعه app/build/almukh.apk، ويحتاج ANDROID_HOME وgradle

لا قائمة ملفات هنا: يُشغَّل التطبيق كله مرة، وما فتحه من المستودعين هو ما يُجمع. وفي هذه المرة تُسجَّل حياة المختبر
التي يعيدها التطبيق ويقارن بها. عالم زبير خاص، فلا يدخل git ولا يُنشر ما في app/build.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
from io import BytesIO
from pathlib import Path

APP = Path(__file__).resolve().parent
REPO, OUT = APP.parent, APP / "build"
PYODIDE = "314.0.8"
NPM = "https://registry.npmjs.org"
CDN = f"https://cdn.jsdelivr.net/pyodide/v{PYODIDE}/full/"
#: ما يستورده تطبيق زبير فوق numpy. وما يعتمد عليه كل منها من ملف القفل نفسه
PACKAGES = ("numpy", "httpx", "idna", "starlette", "anyio", "jinja2", "beautifulsoup4")
#: يُجمع كله لا ما فتحته التجربة وحده: بعضه يُستورد داخل الدوال حين يُحتاج
WHOLE = ("zubair.brain", "zubair.web", "zubair.motivation")
PYODIDE_FILES = ("pyodide.mjs", "pyodide.asm.mjs", "pyodide.asm.wasm", "python_stdlib.zip", "pyodide-lock.json")
FONTS = {  # الحزمة ونسختها ← ملفاتها وأسماؤها في الصفحة
    "@fontsource/ibm-plex-sans-arabic@6.0.0": {
        f"ibm-plex-sans-arabic-{script}-{weight}-normal.woff2": f"plex-{script}-{weight}.woff2"
        for script in ("arabic", "latin")
        for weight in (400, 600)
    },
    "@fontsource-variable/noto-naskh-arabic@6.0.0": {"noto-naskh-arabic-arabic-wght-normal.woff2": "naskh.woff2"},
}
LAB_MAP, LAB_TICKS = 170_001, 600


def fetch(url: str, print_: str = "") -> bytes:
    """من الذاكرة المؤقتة إن سبق تنزيله. و`print_` بصمة SHA-256 إن كانت معروفة."""
    kept = OUT / "cache" / hashlib.sha256(url.encode()).hexdigest()[:16]
    if not kept.exists():
        for wait in (1, 3, 9, 0):
            try:
                with urllib.request.urlopen(url, timeout=60) as r:
                    data = r.read()
                break
            except OSError:
                if not wait:
                    raise
                time.sleep(wait)
        if print_ and hashlib.sha256(data).hexdigest() != print_:
            raise SystemExit(f"بصمة لا تطابق: {url}")
        kept.parent.mkdir(parents=True, exist_ok=True)
        kept.write_bytes(data)
    return kept.read_bytes()


def unpack(package: str, wanted: dict[str, str], folder: Path) -> None:
    """ملفات من حزمة npm: {اسمها فيها: اسمها هنا}."""
    name, version = package.rsplit("@", 1)
    data = fetch(f"{NPM}/{name}/-/{name.split('/')[-1]}-{version}.tgz")
    folder.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=BytesIO(data)) as tar:
        for member in tar.getmembers():
            here = wanted.get(Path(member.name).name)
            if here and member.isfile():
                (folder / here).write_bytes(tar.extractfile(member).read())
    missing = [h for h in wanted.values() if not (folder / h).exists()]
    if missing:
        raise SystemExit(f"{package}: لم أجد {missing}")


def rehearse(zubair: Path) -> tuple[dict[str, Path], dict]:
    """يشغّل كل ما في التطبيق مرة ← الملفات التي فتحها، وحياة المختبر."""
    opened: set[Path] = set()
    sys.addaudithook(lambda event, args: event == "open" and isinstance(args[0], str) and opened.add(Path(args[0])))
    sys.path[:0] = [str(APP), str(REPO), str(zubair)]
    import life

    with tempfile.TemporaryDirectory() as folder:
        app = life.App(folder)
        app.call("run", '{"beats": 300}')
        app.call("save", "{}")
        life.App(folder)
        app.call("hear", '{"text": "يشرب الماء"}')
        app.call("person", '{"traits": {}, "steps": [{"event": {"loss": 0.9}}, {"hours": 6}]}')
        app.call("future", json.dumps({"state": [0.5] * 5, "plans": [[0.5] * 5, [0.2] * 5]}))
        app.call("exam", '{"seeds": [1], "ticks": 20}')
        asyncio.run(speak(app))
    lab = life.lab(LAB_MAP, LAB_TICKS)
    check(lab)
    code = {Path(m.__file__) for m in list(sys.modules.values()) if getattr(m, "__file__", None)}
    for name in WHOLE:
        code |= set(Path(sys.modules[name].__file__).parent.rglob("*.py"))
    files = {}
    for root in (REPO, zubair):
        for path in code | {p for p in opened if p.suffix == ".npz"}:
            path = path.resolve()
            if path.is_relative_to(root) and OUT not in path.parents and path != Path(__file__).resolve():
                files[path.relative_to(root).as_posix()] = path
    return files, lab


async def speak(app) -> None:
    """يفتح ما تفتحه المحادثة: الفهم والصرف والإملاء والصوت والعين وقارئ الحروف."""
    await app.talk("wake", "{}")
    for text in ("وين الماي؟", "القطة حيوان", "شو القطة؟"):
        await app.talk("say", json.dumps({"text": text}))
    await app.talk("aloud", '{"text": "مرحبا"}')
    await app.talk("see", '{"width": 8, "height": 8}', bytes(256))
    await app.talk("print", '{"width": 64, "height": 64}', bytes(4096))


def check(lab: dict) -> None:
    """حلقة التطبيق وحلقة الامتحانات المنشورة تعيشان الحياة نفسها، وإلا فما يعرضه ليس ما قيس."""
    from zubair.world import World

    import exam_wake
    from plastic import PlasticMind

    d, _ = exam_wake.live([PlasticMind.load(1)], [World(seed=lab["seed"])], lab["ticks"])
    if abs(d[0] - lab["d"]) > 1e-9:
        raise SystemExit(f"حياة التطبيق تختلف عن حياة الامتحان: {lab['d']} و{d[0]}")


def commit(repo: Path) -> str:
    def git(*words: str) -> str:
        return subprocess.run(["git", *words], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()

    return git("rev-parse", "--short=10", "HEAD") + (" وبعده تعديل" if git("status", "--porcelain", "*.npz") else "")


def page(zubair: Path, cdn: bool) -> Path:
    files, lab = rehearse(zubair)
    www = OUT / "www"
    shutil.rmtree(www, ignore_errors=True)
    shutil.copytree(APP / "www", www)
    listed, code = [], {}
    for name, path in sorted(files.items()):
        if path.suffix == ".py":
            code[name] = path.read_text(encoding="utf-8")
            continue
        data, there = path.read_bytes(), www / "brain" / name
        there.parent.mkdir(parents=True, exist_ok=True)
        there.write_bytes(data)
        listed.append([name, hashlib.sha256(data).hexdigest()])
    for package, wanted in FONTS.items():
        unpack(package, wanted, www / "fonts")
    core = www / "pyodide"
    unpack(f"pyodide@{PYODIDE}", {n: n for n in PYODIDE_FILES}, core)
    lock = json.loads((core / "pyodide-lock.json").read_text())["packages"]
    wanted = list(PACKAGES)
    for name in wanted:  # تطول القائمة وهي تُقرأ
        wanted += [d for d in lock[name]["depends"] if d not in wanted]
        (core / lock[name]["file_name"]).write_bytes(fetch(CDN + lock[name]["file_name"], lock[name]["sha256"]))
    (www / "brain").mkdir(exist_ok=True)
    (www / "brain" / "code.json").write_text(json.dumps(code, ensure_ascii=False), encoding="utf-8")
    if cdn:
        shutil.rmtree(core)
    about = {
        "pyodide": CDN if cdn else "pyodide/",
        "packages": wanted[1:],
        "commits": [commit(REPO), commit(zubair)],
        "lab": lab,
    }
    (www / "brain" / "files.json").write_text(
        json.dumps(about | {"files": listed}, ensure_ascii=False), encoding="utf-8"
    )
    size = sum(p.stat().st_size for p in www.rglob("*") if p.is_file()) / 1e6
    print(f"{www}: {len(code)} ملف كود و{len(listed)} ملف أوزان، والكل {size:.1f} MB. حياة المختبر D = {lab['d']:.5f}")
    return www


def apk() -> Path:
    """المفتاح في ALMUKH_KEYSTORE وكلمته في ALMUKH_KEYSTORE_PASSWORD. وبلا مفتاح يُصنع واحد في app/build لا يدخل git."""
    env = dict(os.environ)
    if "ALMUKH_KEYSTORE" not in env:
        key = OUT / "almukh.keystore"
        env |= {"ALMUKH_KEYSTORE": str(key), "ALMUKH_KEYSTORE_PASSWORD": "almukh-local"}
        if not key.exists():
            subprocess.run(
                ["keytool", "-genkeypair", "-keystore", key, "-storepass", "almukh-local", "-alias", "almukh"]
                + ["-keyalg", "RSA", "-keysize", "3072", "-validity", "10000", "-dname", "CN=almukh"],
                check=True,
            )
    subprocess.run(["gradle", "-p", APP / "android", "--no-daemon", "-q", "assembleRelease"], check=True, env=env)
    out = OUT / "almukh.apk"
    shutil.copyfile(OUT / "android" / "outputs" / "apk" / "release" / "android-release.apk", out)
    print(f"{out}: {out.stat().st_size / 1e6:.1f} MB")
    return out


def main() -> None:
    args = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    args.add_argument("zubair", type=Path, help="مجلد مستودع زبير")
    args.add_argument("--cdn", action="store_true")
    args.add_argument("--apk", action="store_true")
    got = args.parse_args()
    if not (got.zubair / "zubair" / "world").is_dir():
        raise SystemExit(f"لا أجد عالم زبير في {got.zubair}")
    page(got.zubair.resolve(), got.cdn)
    if got.apk:
        apk()


if __name__ == "__main__":
    main()
