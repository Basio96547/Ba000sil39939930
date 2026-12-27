// يشغّل بايثون في خيط مستقل: المخ والعالم هنا، والصفحة ترسم ما يصلها فقط.
const at = p => new URL(p, self.location.href).href;
const tell = (kind, data) => postMessage({ kind, data });
const LIFE = "/life";
let py, app, list, talking = false, heard = 0, speed = 0, busy = false, due = 0, last = 0, cost = 12, saved = 0;

/** بحث زبير. في تطبيق أندرويد يمرّ من الغلاف (`/net/`)، وفي المتصفح مباشرة إلى ما يسمح بذلك من المواقع. */
const direct = self.fetch.bind(self), APK = self.location.hostname === "appassets.androidplatform.net";
self.fetch = (what, more) => {
  const url = new URL(what.url ?? what, self.location.href);
  if (url.origin === self.location.origin || list?.pyodide.startsWith(url.origin)) return direct(what, more);
  if (APK) return direct("/net/" + encodeURIComponent(url.href), { signal: more?.signal ?? what.signal });
  if (url.pathname.endsWith("/api.php")) url.searchParams.set("origin", "*");
  return direct(url.href, { signal: more?.signal ?? what.signal });
};

// ————— الحفظ: سجل واحد في IndexedDB يُكتب كاملًا أو لا يُكتب —————
const db = () => new Promise((yes, no) => {
  const r = indexedDB.open("almukh", 1);
  r.onupgradeneeded = () => r.result.createObjectStore("life");
  r.onsuccess = () => yes(r.result);
  r.onerror = () => no(r.error);
});
async function store(mode, act) {
  const d = await db();
  try {
    return await new Promise((yes, no) => {
      const t = d.transaction("life", mode), r = act(t.objectStore("life"));
      t.oncomplete = () => yes(r.result);
      t.onerror = t.onabort = () => no(t.error);
    });
  } finally { d.close(); }
}
/** كل ملف تحت مجلد حياته: مخه وعالمه، ودماغ زبير وما تعلّمه منك. */
function parts(folder = LIFE, out = {}) {
  for (const f of py.FS.readdir(folder)) {
    const path = `${folder}/${f}`;
    if (f === "." || f === "..") continue;
    if (py.FS.isDir(py.FS.stat(path).mode)) parts(path, out);
    else out[path.slice(LIFE.length + 1)] = py.FS.readFile(path);
  }
  return out;
}
async function save() {
  ask("save");
  const life = parts();
  try {
    await store("readwrite", s => s.put(life, "now"));
    tell("saved", Date.now());
  } catch (e) { tell("unsaved", String(e)); }
  saved = performance.now();
}

const why = e => String(e.message ?? e).trim().split("\n").at(-1);
const ask = (name, args = {}) => JSON.parse(app.call(name, JSON.stringify(args)));

async function boot() {
  list = await (await fetch(at("brain/files.json"))).json();
  tell("boot", ["يجهّز بايثون", 0.05]);
  const base = new URL(list.pyodide, self.location.href).href;
  const { loadPyodide } = await import(base + "pyodide.mjs");
  py = await loadPyodide({ indexURL: base });
  tell("boot", ["يجهّز numpy", 0.45]);
  await py.loadPackage("numpy", { messageCallback: () => {} });
  if (!py.loadedPackages.numpy) throw new Error("لم تُحمَّل numpy");
  tell("boot", ["يقرأ الأوزان", 0.6]);
  const prints = [], write = (path, data) => {
    py.FS.mkdirTree("/brain/" + path.split("/").slice(0, -1).join("/"));
    py.FS.writeFile("/brain/" + path, data);
  };
  for (const [path, text] of Object.entries(await (await fetch(at("brain/code.json"))).json())) write(path, text);
  await Promise.all(list.files.map(async ([path, print]) => {
    const r = await fetch(at("brain/" + path));
    if (!r.ok) throw new Error(`${path}: ${r.status}`);
    const bytes = new Uint8Array(await r.arrayBuffer());
    const hash = [...new Uint8Array(await crypto.subtle.digest("SHA-256", bytes))];
    const mine = hash.map(b => b.toString(16).padStart(2, "0")).join("");
    if (path.endsWith(".npz")) prints.push({ path, print: mine, same: mine === print });
    write(path, bytes);
  }));
  py.FS.mkdirTree(LIFE);
  let kept;
  try { kept = await store("readonly", s => s.get("now")); } catch (e) { tell("unsaved", String(e)); }
  for (const [f, data] of Object.entries(kept ?? {})) {
    py.FS.mkdirTree(`${LIFE}/${f}`.replace(/\/[^/]*$/, ""));
    py.FS.writeFile(`${LIFE}/${f}`, data);
  }
  tell("boot", ["يستيقظ", 0.8]);
  py.globals.set("tell", (name, part) => tell("progress", [name, part]));
  app = py.runPython(`
import sys
sys.path[:0] = ["/brain/app", "/brain"]
import life
life.App(${JSON.stringify(LIFE)}, tell)`);
  const trouble = app.trouble;
  if (trouble && kept) await store("readwrite", s => s.put(kept, "broken"));  // لا يُمحى ما لم يُقرأ
  prints.sort((a, b) => a.path.localeCompare(b.path));
  tell("ready", { frame: ask("run"), prints, commits: list.commits, lab: list.lab, woke: Boolean(kept) && !trouble, trouble });
}

/** دماغ زبير يستيقظ بعد أن يبدأ هذا يعيش، فلا يؤخر أول نبضة. */
async function wakeTalk() {
  await py.loadPackage(list.packages, { messageCallback: () => {} });
  tell("awake", await talk("wake"));
  talking = true;
}
async function talk(name, args = {}, pixels) {
  const seen = pixels && py.toPy(pixels);
  try { return JSON.parse(await app.talk(name, JSON.stringify(args), seen)); } finally { seen?.destroy(); }
}

// ————— الحياة: `speed` نبضة في الثانية، وما لا يتسع له الوقت يُترك فلا يتأخر العرض —————
function loop() {
  const now = performance.now();
  if (speed && !busy) {
    due = Math.min(due + (now - last) / 1000 * speed, 200);
    const beats = Math.min(Math.floor(due), Math.max(1, Math.floor(80 / cost)));
    if (beats) {
      const frame = ask("run", { beats });
      const spent = performance.now() - now;
      cost = 0.8 * cost + 0.2 * spent / beats;
      due = Math.min(due - beats, speed * 0.1);
      tell("frame", { frame, cost });
    }
    if (performance.now() - saved > 20000) save();
  }
  if (talking && now - heard > 2000) {  // ما بادر به زبير وحده
    heard = now;
    const said = JSON.parse(app.news());
    if (said.length) tell("said", said);
  }
  last = now;
  setTimeout(loop, speed ? 16 : 100);
}

onmessage = async ({ data: { id, name, args, pixels } }) => {
  if (name === "speed") { speed = args; due = 1; if (!args && app) await save(); return; }
  if (name === "talk") {  // لا توقف حياته: قد تنتظر الشبكة ثواني
    try {
      postMessage({ kind: "answer", id, data: await talk(args.do, args.with, pixels) });
      if (!["see", "print", "aloud"].includes(args.do)) await save();
    } catch (e) { postMessage({ kind: "answer", id, error: why(e) }); }
    return;
  }
  busy = true;
  try {
    const out = ask(name, args);
    postMessage({ kind: "answer", id, data: out });
    if (["move", "flip"].includes(name)) await save();
  } catch (e) {
    postMessage({ kind: "answer", id, error: why(e) });
  }
  busy = false;
};

boot().then(() => {
  last = saved = performance.now();
  loop();
  return wakeTalk().catch(e => tell("mute", why(e)));
}, e => tell("failed", String(e.message ?? e)));
