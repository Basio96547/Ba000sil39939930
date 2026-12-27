import { drawMap, watch } from "./map.mjs";

const $ = id => document.getElementById(id);
const worker = new Worker(new URL("worker.mjs", import.meta.url), { type: "module" });
const waiting = new Map();
let calls = 0, frame, speed = 14, playing = false, cost = 12, info, spokeAt = 0;

/** عنصر جديد: النصوص تُكتب نصًا لا HTML، فلا يُنفَّذ شيء يكتبه أحد. */
const el = (tag, props = {}, ...inside) => {
  const e = Object.assign(document.createElement(tag), props);
  e.append(...inside);
  return e;
};
const fill = (box, items) => box.replaceChildren(...items);
const num = (v, n = 2) => v.toFixed(n).replace("-", "\u2212");
const ltr = v => el("bdi", { dir: "ltr", textContent: v });
const pct = v => `${Math.round(v * 100)}%`;

const ask = (name, args) => new Promise((yes, no) => {
  waiting.set(++calls, [yes, no]);
  worker.postMessage({ id: calls, name, args });
});
/** ينادي المخ ويعطّل الزر حتى يجيب. والخطأ يُكتب للناظر كما هو. */
async function press(button, note, act) {
  button.disabled = true;
  try { await act(); } catch (e) { note.textContent = `لم ينجح: ${e.message}`; note.className = "bad"; }
  button.disabled = false;
}

// ————— حياته —————

function setPlaying(on) {
  playing = on;
  worker.postMessage({ name: "speed", args: on ? speed : 0 });
  $("play").setAttribute("aria-pressed", on);
  $("play").lastChild.textContent = on ? "توقّف" : "عِش";
  $("playIcon").setAttribute("d", on ? "M6 4h4v16H6zM14 4h4v16h-4z" : "M7 4v16l13-8z");
}

const row = (name, width, value, more = {}) => {
  const bar = el("i", { className: more.bar ?? "" });
  bar.style.setProperty("--w", `${Math.max(0, Math.min(100, width))}%`);
  if (more.x !== undefined) bar.style.setProperty("--x", more.x);
  return el("p", { className: more.className ?? "" }, el("span", {}, ...[name].flat()), bar, el("b", {}, value));
};
/** شريط من الوسط: يمينًا فوق المعتاد، ويسارًا دونه. */
const swing = ([name, v], most) => {
  const w = Math.min(50, Math.abs(v) / most * 50);
  return row(name, w, ltr(num(v)), { bar: "two-way", x: `${(v > 0 ? 50 : 50 - w) / (100 - w) * 100}%` });
};

function show(f) {
  frame = f;
  const day = Math.floor(f.tick / 240) + 1, hour = f.tick % 240 / 10;
  const time = `${Math.floor(hour)}:${String(Math.floor(hour % 1 * 60)).padStart(2, "0")}`;
  $("clock").replaceChildren(`اليوم ${day}، الساعة `, ltr(time));
  watch($("map"), f, $("real").checked);
  $("map").setAttribute("aria-label", `الخريطة كما يتذكرها. يفعل الآن: ${f.act}`);

  // عند السرعة القصوى يتكلم أسرع مما يُقرأ، فتتبدل الجملة مرتين في الثانية على الأكثر
  const line = f.log.at(-1);
  if (performance.now() - spokeAt > 500 || !playing) {
    spokeAt = performance.now();
    $("speech").textContent = line?.text ?? "لم يقل شيئًا بعد";
    $("truth").textContent = !line ? "" : line.true === null ? "قالها الآن، ولم يصل بعد"
      : line.true ? (line.tense === "مستقبل" ? "صدق: وصل إليه" : "صدق: هذا ما وقع في العالم")
      : "لم يصدق";
    $("truth").className = line?.true === false ? "bad" : "soft";
    $("mean").textContent = num(f.mean, 3);
    const [kept, said] = f.told["مستقبل"];
    $("honest").textContent = said ? pct(kept / said) : "—";
    $("honestNote").textContent = said ? `صدق «سأذهب إلى»: ${kept} من ${said}` : "صدق «سأذهب إلى». لم يقلها بعد";
  }
  fill($("needs"), f.needs.map(([n, v]) => row(n, v * 100, pct(v))));
  const top = f.offers.map(o => o.worth), most = Math.max(...top), least = Math.min(...top, most - 0.05);
  fill($("offers"), f.offers.map(o => row(
    [o.name, el("small", { textContent: o.far ? ` على بُعد ${o.far}` : "" })],
    8 + 92 * (o.worth - least) / (most - least), ltr(num(o.worth, 3)), { className: o.won ? "won" : "" })));
  fill($("feelings"), f.feelings.map(v => swing(v, 1.5)));

  $("flip").setAttribute("aria-pressed", f.flipped);
  $("flip").textContent = f.flipped ? "أعد الطعام كما كان" : "اقلب الطعام";
  $("learning").textContent = `${f.open ? `يتعلم الآن، وتعلّمه مفتوح ${pct(f.open)}.` : "تعلّمه مغلق، لأن توقعاته تصيب."} تغيّر من أوزانه منذ ولادته ${num(f.changed * 100, 2)}%.`;
  const { أنا: me, غيري: other } = f.mine;
  $("mine").textContent = `حين يمشي وحده عرف أنه هو ${me[0]} من ${me[1]}. وحين دُفع عرف أنه غيره ${other[0]} من ${other[1]}.`;

  const worst = Math.max(0.1, ...f.days.map(d => d[0]));
  fill($("days"), f.days.map(([d, , flipped]) => {
    const i = el("i", { className: flipped ? "flipped" : "", title: num(d, 3) });
    i.style.setProperty("--h", `${d / worst * 100}%`);
    return i;
  }));
  const s = f.stats;
  $("daysNote").textContent = (f.days.length ? `كل عمود يوم، وأعلى عمود ${num(Math.max(...f.days.map(d => d[0])), 3)}. الأقصر أريح، والبنفسجي طعامه مقلوب. ` : "يظهر أول عمود بعد يوم كامل: 240 نبضة. ")
    + `على هذه الخريطة أكل ${s.eats_red} حمراء و${s.eats_purple} بنفسجية، وشرب ${s.drinks}، وأُغمي عليه ${s.faints}. الخريطة رقم ${f.seed}.`;
}

$("play").onclick = () => setPlaying(!playing);
for (const b of document.querySelectorAll("[data-speed]")) b.onclick = () => {
  speed = Number(b.dataset.speed);
  for (const o of document.querySelectorAll("[data-speed]")) o.setAttribute("aria-pressed", o === b);
  setPlaying(true);
};
document.querySelector("[data-speed='14']").setAttribute("aria-pressed", "true");
$("real").onchange = () => show(frame);
$("ask").onclick = () => press($("ask"), $("truth"), async () => { spokeAt = 0; show(await ask("ask", {})); });
for (const b of document.querySelectorAll("[data-push]")) b.onclick = () => press(b, $("pushed"), async () => {
  const f = await ask("push", { way: b.dataset.push }), p = f.pushed;
  show(f);
  const said = p && (p.other >= 0.5 ? `قال: غيري حرّكني. ثقته ${pct(p.other)}.` : `قال: أنا تحركت. ثقته ${pct(1 - p.other)}. أخطأ.`);
  $("pushed").className = p && p.want !== p.done && p.other < 0.5 ? "bad" : "good";
  $("pushed").textContent = !p ? "هو في إغماء، فلا يختار ولا يُسأل. جرّب بعد أن يفيق."
    : p.want === p.done ? `كان يريد «${p.want}» أصلًا، فدفعتك لا يمكن تمييزها.` : `أراد «${p.want}» فوقع «${p.done}». ${said}`;
});
$("flip").onclick = () => press($("flip"), $("learning"), async () => show(await ask("flip", { on: !frame.flipped })));
const newMap = () => 200000 + Math.floor(Math.random() * 800000);
$("move").onclick = () => press($("move"), $("saved"), async () => show(await ask("move", { seed: newMap(), fresh: false })));
let sure = 0;
$("born").onclick = () => {
  if (performance.now() - sure > 4000) {  // يُمحى ما تعلّمه، فيُسأل مرة
    sure = performance.now();
    $("born").textContent = "يُمحى كل ما تعلّمه. اضغط للتأكيد";
    setTimeout(() => { $("born").textContent = "مخ جديد"; }, 4000);
    return;
  }
  sure = 0;
  $("born").textContent = "مخ جديد";
  press($("born"), $("saved"), async () => show(await ask("move", { seed: newMap(), fresh: true })));
};

// ————— امتحان —————

const guess = () => {
  const n = Number($("maps").value) * 0.35 + 0.65;  // الدفعة أرخص من جسد لكل خريطة
  const s = Math.max(5, Math.round(Number($("ticks").value) * cost * 2 * n / 1000));
  $("examNote").className = "soft";
  $("examNote").textContent = `نحو ${s < 90 ? `${s} ثانية` : `${Math.round(s / 60)} دقائق`} على هذا الجهاز. وتتوقف حياته أثناءها.`;
};
$("maps").onchange = $("ticks").onchange = guess;
let running = null;
const examRow = ([name, r], most, best) => {
  const bar = el("i");
  bar.style.setProperty("--w", `${r.d === undefined ? 0 : Math.max(0.6, r.d / most * 100)}%`);
  return el("p", { className: name === best ? "best" : "" }, el("span", { textContent: name }), el("b", {}, r.d === undefined ? pct(r.part) : num(r.d, 3)), bar);
};
$("examForm").onsubmit = e => {
  e.preventDefault();
  const first = Number($("seed").value), n = Number($("maps").value), ticks = Number($("ticks").value);
  const button = $("examForm").querySelector("button"), rows = new Map();
  running = ([name, part]) => {
    rows.set(name, { part });
    $("examNote").textContent = `يعيش الآن: ${name}`;
    fill($("examBars"), [...rows].map(r => examRow(r, 1)));
  };
  fill($("examTable"), []);
  press(button, $("examNote"), async () => {
    const out = await ask("exam", { seeds: Array.from({ length: n }, (_, i) => first + i), ticks });
    const most = Math.max(...out.map(r => r.d)), best = out.reduce((a, b) => b.d < a.d ? b : a).name;
    fill($("examBars"), out.map(r => examRow([r.name, r], most, best)));
    $("examNote").textContent = `D: بُعد الجسد عن توازنه، والأقصر أفضل. الأفضل هنا: ${best}. ${n} خرائط من رقم ${first}، و${ticks} نبضة على كل منها.`;
    const head = ["", "أُغمي عليه", "أكل حمراء", "أكل بنفسجية", "شرب"];
    fill($("examTable"), [table(head, out.map(r => [r.name, r.faints, r.eats_red, r.eats_purple, r.drinks]))]);
  }).finally(() => { running = null; });
};
const table = (head, rows) => el("table", {},
  el("thead", {}, el("tr", {}, ...head.map(h => el("th", { textContent: h })))),
  el("tbody", {}, ...rows.map(r => el("tr", {}, ...r.map(c => el("td", {}, c instanceof Node ? c : String(c)))))));

// ————— كلام —————

const speak = (act, args = {}, pixels) => new Promise((yes, no) => {
  waiting.set(++calls, [yes, no]);
  worker.postMessage({ id: calls, name: "talk", args: { do: act, with: args }, pixels }, pixels ? [pixels.buffer] : []);
});
const KEPT = "almukh-thread";
let thread = [];
/** يضيف دورًا إلى المحادثة. و`keep` يُحفظ معها، فتعود بعد الإغلاق. */
function put(node, keep) {
  $("thread").append(node);
  if (keep) {
    thread = [...thread, keep].slice(-60);
    try { localStorage.setItem(KEPT, JSON.stringify(thread)); } catch { /* مساحة ممتلئة: تبقى على الشاشة */ }
  }
  if (!$("talk").hidden) node.scrollIntoView({ block: "end" });
  return node;
}
const mine = (text, picture) => el("div", { className: "mine" }, ...(picture ? [picture] : []), el("p", { textContent: text }));
const small = (textContent, className = "soft") => el("p", { className, textContent });
const chips = (...all) => el("div", { className: "chips" }, ...all.map(([textContent, onclick]) => el("button", { type: "button", textContent, onclick })));

/** جوابه، ومن أي ذاكرة، وهل يصدّقه العالم. */
function his(l, fresh) {
  const box = el("div", { className: "his" });
  if (l.text) box.append(el("p", { className: "naskh", textContent: l.text }));
  if (l.need) box.append(el("div", { className: "rows" }, row(`نقص ${l.need[0]}`, l.need[1] * 100, pct(l.need[1]))));
  if (l.cells?.length && fresh) {
    const c = el("canvas", { ariaLabel: "المكان على خريطته" });
    box.append(c);
    requestAnimationFrame(() => drawMap(c, frame, { marks: l.cells }));
  }
  const truth = l.true === true ? " قابلته بعالمه: صحيح." : l.true === false ? " قابلته بعالمه: ليس كذلك." : "";
  box.append(small(`${l.who === "جسده" ? "من ذاكرة جسده." : l.kind === "initiative" ? "زبير، بدأ وحده." : "من دماغ زبير."}${truth}${l.note ? ` ${l.note}.` : ""}`, l.true === false ? "bad" : "soft"));
  if (!fresh || !l.text) return box;
  const buttons = chips(["اسمعه", e => listen(e.target, l.text)]);
  if (l.judge) {
    const judged = (verdict, correction = "") => { for (const b of [...buttons.children].slice(1)) b.remove(); return talkTo("judge", { verdict, correction }); };
    buttons.append(...chips(["أحسنت", () => judged("praise")], ["صحّح له", () => askFor(box, "ما الصحيح؟", v => judged("correct", v))]).children);
  }
  box.append(buttons);
  return box;
}
function askFor(box, label, done) {
  const input = el("input", { type: "text", dir: "rtl", maxLength: 120, required: true, ariaLabel: label, placeholder: label });
  const form = el("form", { className: "form", onsubmit: e => { e.preventDefault(); form.remove(); done(input.value.trim()); } }, input, el("button", { className: "main", textContent: "تم" }));
  box.append(form);
  input.focus();
}
let sound;
async function listen(button, text) {
  button.disabled = true;
  try {
    const wav = await speak("aloud", { text });
    if (!wav) { button.textContent = "لا حروف فيها يعرف نطقها"; return; }
    sound?.pause();
    sound = new Audio(`data:audio/wav;base64,${wav}`);
    await sound.play();
  } catch (e) { button.textContent = `لم ينجح: ${e.message}`; }
  button.disabled = false;
}

function page(p) {
  const box = el("div", { className: "his" }, el("p", {}, el("b", { textContent: p.title })));
  if (p.warning) { box.append(small(p.warning)); return box; }
  box.append(el("blockquote", { textContent: p.text }), small(`المصدر: ${p.source}`), small(`فهم منه: ${p.facts.join("، ")}`));
  const save = chips(["احفظ ما فهمه", async () => {
    save.remove();
    try { const out = await speak("absorb"); box.append(small(out.note)); } catch (e) { box.append(small(`لم ينجح: ${e.message}`, "bad")); }
  }]);
  box.append(save);
  return box;
}
function hearHim(out) {
  for (const l of out.said) put(his(l, true), { ...l, cells: [] });
  if (out.page) put(page(out.page));
  if (out.trouble) put(small(out.trouble, "bad"));
  if (out.offer) {
    const box = put(el("div", { className: "his" }, small("لا يحفظ ما يخالف ما علّمته، أو ما شكّ فيه، إلا بإذنك.")));
    box.append(chips(["احفظها", () => { box.remove(); talkTo("learn", { keep: true }); }], ["لا", () => { box.remove(); talkTo("learn", { keep: false }); }]));
  }
}
let turns = Promise.resolve();
/** دور بعد دور: ما يُكتب وهو يبحث ينتظر دوره. */
function talkTo(act, args, note = "يقرأ") {
  turns = turns.then(async () => {
    const wait = put(small(note));
    try {
      const out = await speak(act, args);
      wait.remove();
      hearHim(out);
      if (out.wonder && $("curious").checked) talkTo("lookup", { word: out.wonder }, `يبحث عن «${out.wonder}»`);
    } catch (e) { wait.remove(); put(small(`لم ينجح: ${e.message}`, "bad")); }
  });
  return turns;
}
function say(text) {
  document.querySelector("#thread .intro")?.remove();
  $("tries").hidden = true;
  put(mine(text), { me: text });
  talkTo("say", { text });
}
$("sayForm").onsubmit = e => {
  e.preventDefault();
  const text = $("say").value.trim();
  if (!text) return;
  $("say").value = "";
  say(text);
};
fill($("tries"), chips(...["وين الماي؟", "شو أكلت اليوم؟", "وين رايح؟", "القطة حيوان", "شو القطة؟"].map(t => [t, () => say(t)])).children);

/** بكسلات الصورة على لوحة عرضها `w` وارتفاعها `h`. */
function pixelsOf(image, w, h) {
  const c = el("canvas", { width: w, height: h }), g = c.getContext("2d", { willReadFrequently: true });
  g.fillStyle = "#fff";
  g.fillRect(0, 0, w, h);
  g.drawImage(image, 0, 0, w, h);
  return new Uint8Array(g.getImageData(0, 0, w, h).data.buffer);
}
const RETINA = 64, PAGE = 2000;  // ما تراه عين زبير، وأطول ضلع لصفحة يقرأ حروفها
$("shot").onclick = () => $("photo").click();
$("photo").onchange = async () => {
  const [file] = $("photo").files;
  $("photo").value = "";
  if (!file) return;
  document.querySelector("#thread .intro")?.remove();
  $("tries").hidden = true;
  const url = URL.createObjectURL(file), image = el("img", { src: url, alt: "الصورة التي أريته" });
  try { await image.decode(); } catch { put(small("هذا الملف ليس صورة يقدر الجهاز أن يفتحها.", "bad")); return; }
  put(mine("", image));
  const box = put(el("div", { className: "his" })), look = () => pixelsOf(image, RETINA, RETINA), size = { width: RETINA, height: RETINA };
  const failed = e => box.append(small(`لم ينجح: ${e.message}`, "bad"));
  try {
    const got = await speak("see", size, look());
    box.append(small(got.dark ? "الصورة مظلمة، فلا يرى فيها شيئًا." : got.known ? `يظنها: ${got.known.name}. الشبه ${pct(got.known.similarity)}، وثقته ${pct(got.known.confidence)}.` : "لم ير مثلها من قبل."));
  } catch (e) { failed(e); return; }
  box.append(chips(["سمِّها له", () => askFor(box, "ما هذا؟", async name => {
    try {
      const out = await speak("name", { ...size, name }, look());
      box.append(small(!out.learned ? "لم يجد في الصورة شكلًا واضحًا، فلم يتعلم منها." : out.knew === name ? `عرفها قبل أن تسمّيها: ${name}. ثبّتها.` : `تعلّم شكلها: ${name}. صار يعرف ${out.known_count} من الأشياء.`));
    } catch (e) { failed(e); }
  })], ["اقرأ المكتوب فيها", async e => {
    e.target.disabled = true;
    const k = Math.min(1, PAGE / Math.max(image.naturalWidth, image.naturalHeight));
    const w = Math.max(1, Math.round(image.naturalWidth * k)), h = Math.max(1, Math.round(image.naturalHeight * k));
    const rgba = pixelsOf(image, w, h), gray = new Uint8Array(w * h);
    for (let i = 0; i < gray.length; i++) gray[i] = 0.299 * rgba[4 * i] + 0.587 * rgba[4 * i + 1] + 0.114 * rgba[4 * i + 2];
    try {
      const out = await speak("print", { width: w, height: h }, gray);
      if (out.lines.length) box.append(el("blockquote", {}, ...out.lines.map(t => el("p", { textContent: t }))), small(`ثقته بالقراءة ${pct(out.sure)}.`));
      else box.append(small(`لم يقرأ فيها ما يوثق به. ${out.warning ?? ""}`));
    } catch (err) { failed(err); }
  }]));
  box.scrollIntoView({ block: "end" });
};
$("curious").onchange = () => press($("curious"), $("heard"), async () => { $("curious").checked = await speak("curious", { on: $("curious").checked }); });
try { thread = JSON.parse(localStorage.getItem(KEPT)) ?? []; } catch { thread = []; }
if (thread.length) {
  $("tries").hidden = true;
  fill($("thread"), thread.map(l => l.me ? mine(l.me) : his(l, false)));
}

// ————— كلمة —————

const heard = h => {
  const [best, ...rest] = h.readings;
  const box = el("div", { className: "heard" }, el("p", { className: "naskh", textContent: best.word || h.word }),
    el("p", {}, `${best.kind}${best.root ? `، جذره ${[...best.root].join(" ")}` : ""}. ثقته بالقراءة ${pct(best.sure)}.`));
  const others = rest.filter(r => r.word && r.sure >= 0.01);
  if (others.length) box.append(el("p", { className: "soft" }, "وقد تكون: ", others.map(r => `${r.word} ${pct(r.sure)}`).join("، ")));
  if (h.family.length) box.append(el("p", { className: "family" }, "يشتق منه: ", ...h.family.map(w => el("span", { className: "naskh" }, `${w.word} `, el("small", { className: "soft", textContent: `(${w.concept}، ثقته ${pct(w.sure)}) ` })))));
  const s = h.sense;
  if (!s) box.append(el("p", { className: "soft", textContent: "لم يسمع جسده بهذه الكلمة، فلا يربطها بشيء في عالمه." }));
  else if (s.cells) {
    box.append(el("p", {}, `في عالمه: ${s.name}. `, s.cells.length ? `يتذكره الآن في ${s.cells.length} من الخانات:` : "لا يتذكر مكانه على هذه الخريطة بعد."));
    if (s.cells.length) {
      const c = el("canvas", { ariaLabel: `أماكن ${s.name} في ذاكرته` });
      box.append(c);
      requestAnimationFrame(() => drawMap(c, frame, { marks: s.cells }));
    }
  } else box.append(el("p", {}, `في عالمه: ${s.name}. ${s.times ? `فعله ${s.times} مرة في آخر ما يتذكره.` : "لا يتذكر أنه فعله بعد."}`));
  return box;
};
$("wordForm").onsubmit = e => {
  e.preventDefault();
  press($("wordForm").querySelector("button"), $("heard"), async () => {
    const out = await ask("hear", { text: $("text").value });
    $("heard").className = "";
    fill($("heard"), out.length ? out.map(heard) : [el("p", { textContent: "لم أجد كلمة عربية يستطيع قراءتها. أطول ما يقرؤه 14 حرفًا." })]);
  });
};

// ————— إنسان —————

const TRAITS = [["neuroticism", "سرعة القلق", -2, 2, 0], ["extraversion", "حب الناس", -2, 2, 0], ["past_pain", "ألم قديم", 0, 1, 0.2], ["negative_belief", "ظنه السيئ بنفسه", 0, 1, 0.2]];
const EVENTS = [["خسارة", { loss: 0.9 }], ["نقد", { criticism: 0.9 }], ["خطر", { threat: 0.9 }], ["خبر سار", { pleasant: 0.9 }], ["خسارة ومعه سند", { loss: 0.9, support: 1 }], ["خسارة بلا نوم", { loss: 0.9, sleep_loss: 1, support: 0 }]];
let steps = [];
async function live() {
  const traits = Object.fromEntries(TRAITS.map(([k]) => [k, Number($(k).value)]));
  const out = await ask("person", { traits, steps: steps.map(([, s]) => s) });
  fill($("felt"), out.names.map((n, i) => swing([n, out.path.at(-1)[i]], 2)));
  $("story").textContent = steps.length ? `ما مرّ به: ${steps.map(([n]) => n).join("، ")}.` : "لم يمرّ به شيء بعد. اختر حدثًا.";
}
const relive = () => live().catch(e => { $("story").textContent = `لم ينجح: ${e.message}`; });
fill($("traits"), TRAITS.map(([k, name, min, max, v]) => {
  const out = el("output", {}, ltr(num(v, 1)));
  const input = el("input", { id: k, type: "range", min, max, step: 0.1, value: v });
  input.oninput = () => out.replaceChildren(ltr(num(Number(input.value), 1)));
  input.onchange = relive;
  return el("label", {}, name, out, input);
}));
const step = (name, what) => el("button", { type: "button", textContent: name, onclick: () => { steps = what ? [...steps, [name, what]] : []; relive(); } });
fill($("events"), [...EVENTS.map(([n, event]) => step(n, { event })), step("مرّت 6 ساعات", { hours: 6 }), step("من أوله", null)]);

async function imagine() {
  const plan = i => info.choices.map((_, j) => j === i ? 0.9 : 0.2);
  const [a, b] = [$("planA"), $("planB")].map(s => s.selectedIndex);
  const out = await ask("future", { state: [0.5, 0.5, 0.5, 0.5, 0.5], plans: [plan(a), plan(b)] });
  const end = out.paths.map(p => p.at(-1));
  fill($("future"), [table(["بعد 10 سنوات، والبداية 50%", info.choices[a], info.choices[b]], out.names.map((n, i) => [n, pct(end[0][i]), pct(end[1][i])])),
    el("p", { textContent: a === b ? "القراران واحد." : `يتخيل أن «${info.choices[out.better]}» أرضى له في آخرها.` })]);
}
$("planA").onchange = $("planB").onchange = () => imagine().catch(e => { $("future").textContent = `لم ينجح: ${e.message}`; });

// ————— تحقّق —————

$("lab").onclick = () => press($("lab"), $("labSays"), async () => {
  const { lab } = info;
  $("labSays").className = "soft";
  $("labSays").textContent = "يعيشها الآن";
  running = ([, part]) => { $("labBar").style.width = pct(part); };
  try {
    const mine = await ask("lab", { seed: lab.seed, ticks: lab.ticks });
    const same = [...mine.acts].filter((a, i) => a === lab.acts[i]).length;
    const all = same === lab.ticks && mine.acts.length === lab.ticks && mine.said.join() === lab.said.join();
    $("labBar").style.width = "100%";
    $("labSays").className = all ? "good" : "bad";
    $("labSays").textContent = `تطابق ${same} فعلًا من ${lab.ticks}، و${all ? "آخر ما قاله هو نفسه" : "اختلف شيء"}. بُعده عن توازنه: هنا ${num(mine.d, 5)}، وفي المختبر ${num(lab.d, 5)}.`;
  } finally { running = null; }
});

// ————— البداية والتنقل —————

function route() {
  const name = ["life", "talk", "exam", "person", "proof"].find(n => `#${n}` === location.hash) ?? "life";
  for (const s of document.querySelectorAll("main > section")) s.hidden = s.id !== name;
  for (const a of document.querySelectorAll("nav a")) a.toggleAttribute("aria-current", a.hash === `#${name}`);
  scrollTo(0, 0);
  if (frame && name === "life") show(frame);
  if (name === "talk") $("sayForm").scrollIntoView({ block: "end" });
}
for (const a of document.querySelectorAll("nav a")) a.onclick = e => { e.preventDefault(); location.replace(a.hash); };
addEventListener("hashchange", route);
addEventListener("resize", () => frame && show(frame));
let resume = false;
document.addEventListener("visibilitychange", () => {  // لا يعيش والشاشة مطفأة: البطارية، ويُحفظ عند الخروج
  if (document.hidden) { resume = playing; if (playing) setPlaying(false); } else if (resume) setPlaying(true);
});

const news = {
  boot: ([text, part]) => { $("bootText").textContent = text; $("bootBar").style.width = pct(part); },
  failed: why => {
    $("bootText").textContent = "لم يستيقظ المخ";
    document.querySelector("#boot .soft").textContent = `${why}. حدّث «Android System WebView» أو المتصفح ثم افتح التطبيق من جديد.`;
  },
  frame: d => { cost = d.cost; show(d.frame); },
  progress: d => running?.(d),
  saved: at => { $("saved").textContent = `حُفظت حياته على هذا الجهاز الساعة ${new Date(at).toLocaleTimeString("ar-u-nu-latn", { hour: "numeric", minute: "2-digit" })}. إن أغلقت التطبيق يكمل من هنا.`; },
  unsaved: why => { $("saved").textContent = `لم تُحفظ حياته: ${why}`; $("saved").className = "bad"; },
  awake: d => {
    for (const id of ["say", "send", "shot", "curious"]) $(id).disabled = false;
    $("say").placeholder = "اكتب له";
    $("curious").checked = d.curious;
    if (d.lost) put(small("لم أستطع قراءة ما تعلّمه زبير منك، فبدأ من جديد. القديم محفوظ جانبًا ولم يُمحَ.", "bad"));
  },
  mute: why => { $("say").placeholder = "لم يستيقظ دماغ زبير"; put(small(`لا يقدر أن يردّ الآن: ${why}`, "bad")); },
  said: all => hearHim({ said: all }),
  ready: d => {
    info = { lab: d.lab, choices: ["التعلّم", "العمل", "التواصل", "العناية بالنفس", "المخاطرة"] };
    document.body.classList.add("ready");
    route();
    show(d.frame);
    if (d.trouble) { $("saved").textContent = `لم أستطع إيقاظ حياته المحفوظة، فبدأ حياة جديدة. القديمة محفوظة جانبًا. السبب: ${d.trouble}`; $("saved").className = "bad"; }
    else if (d.woke) $("saved").textContent = "استيقظ بما تعلّمه من قبل، ويكمل من حيث توقف.";
    const his = p => p.path.startsWith("zubair/"), sameOf = all => `${all.filter(p => p.same).length} من ${all.length}`;
    $("printsNote").textContent = `المخ: ${sameOf(d.prints.filter(p => !his(p)))} ملف أوزان كما هو في المستودع العام عند الالتزام ${d.commits[0]}. ودماغ زبير: ${sameOf(d.prints.filter(his))} كما هو في مستودعه الخاص عند ${d.commits[1]}. حُسبت البصمة الآن من الملفات التي قرأها.`;
    $("printsNote").className = d.prints.every(p => p.same) ? "good" : "bad";
    fill($("prints"), [table(["الملف", "SHA-256", ""], d.prints.map(p => [ltr(p.path), ltr(p.print.slice(0, 16)), p.same ? "مطابق" : "مختلف"]))]);
    $("seed").value = newMap();
    guess();
    for (const [box, i] of [[$("planA"), 0], [$("planB"), 1]]) {
      fill(box, info.choices.map(c => el("option", { textContent: c })));
      box.selectedIndex = i;
    }
    relive();
    imagine().catch(() => {});
    setPlaying(true);
  },
};
worker.onmessage = ({ data }) => {
  if (data.kind !== "answer") { news[data.kind](data.data); return; }
  const [yes, no] = waiting.get(data.id);
  waiting.delete(data.id);
  data.error ? no(new Error(data.error)) : yes(data.data);
};
worker.onerror = e => news.failed(e.message || "تعذّر تشغيل الخيط");
