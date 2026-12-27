// الخريطة كما يتذكرها: ما لم يره يبقى بلون المخ، وما رآه يُرسم فوقه.
const N = 16;
const [BLANK, , WALL, WATER, THORN, HOME, BUSH, RED, PURPLE, UNSURE, NOVEL] = Array(11).keys();
const calm = matchMedia("(prefers-reduced-motion: reduce)");
const seen = new WeakMap();  // اللوحة ← مكان الجسد المرسوم، ليمشي بين الخانتين ولا يقفز

export function watch(canvas, frame, real) {
  const s = seen.get(canvas) ?? { at: [...frame.pos] };
  seen.set(canvas, Object.assign(s, { frame, real }));
  const far = Math.abs(s.at[0] - frame.pos[0]) + Math.abs(s.at[1] - frame.pos[1]);
  if (calm.matches || far > 1.5) s.at = [...frame.pos];
  if (!s.live) { s.live = true; requestAnimationFrame(() => step(canvas, s)); }
}
function step(canvas, s) {
  const [dx, dy] = [s.frame.pos[0] - s.at[0], s.frame.pos[1] - s.at[1]];
  s.at = Math.abs(dx) + Math.abs(dy) < 0.02 ? [...s.frame.pos] : [s.at[0] + dx * 0.3, s.at[1] + dy * 0.3];
  drawMap(canvas, s.frame, { real: s.real, at: s.at });
  s.live = s.at[0] !== s.frame.pos[0] || s.at[1] !== s.frame.pos[1];
  if (s.live) requestAnimationFrame(() => step(canvas, s));
}

export function drawMap(canvas, f, { real = false, at = f.pos, marks = null } = {}) {
  if (!canvas.clientWidth) return;
  const c = Math.max(1, Math.round(canvas.clientWidth * (devicePixelRatio || 1) / N)), size = c * N;  // خانة بعدد صحيح من البكسل
  if (canvas.width !== size) canvas.width = canvas.height = size;
  const g = canvas.getContext("2d");
  const probe = canvas.probe ??= Object.assign(document.createElement("i"), { hidden: true });
  if (!probe.isConnected) canvas.after(probe);
  const ink = name => { probe.style.color = `var(--${name})`; return getComputedStyle(probe).color; };
  const color = Object.fromEntries(["field", "ground", "ink", "wall", "water", "red", "purple", "leaf", "night", "soft"].map(k => [k, ink(k)]));
  g.fillStyle = color.field;
  g.fillRect(0, 0, size, size);
  const map = real ? f.real : f.map;
  const each = act => map.forEach((k, i) => k !== BLANK && act(k, i % N * c, Math.floor(i / N) * c));

  g.globalAlpha = 1;
  each((k, x, y) => { g.fillStyle = k === WALL ? color.wall : k === WATER ? color.water : color.ground; g.fillRect(x, y, c, c); });
  if (!marks) {  // الليل يعمّ ما يعرفه، لا ما يجهله
    g.globalAlpha = (1 - f.light) * 0.42;
    each((k, x, y) => { g.fillStyle = color.night; g.fillRect(x, y, c, c); });
    g.globalAlpha = 1;
  }
  each((k, x, y) => sprite(g, k, x, y, c, color));

  if (marks) {
    g.strokeStyle = color.red; g.lineWidth = Math.max(2, c * 0.12);
    for (const [x, y] of marks) g.strokeRect(x * c + 1, y * c + 1, c - 2, c - 2);
  } else if (f.goal) {
    const mid = ([x, y]) => [(x + 0.5) * c, (y + 0.5) * c];
    g.strokeStyle = g.fillStyle = color.ink;
    g.lineWidth = Math.max(2, c * 0.1); g.setLineDash([c * 0.12, c * 0.3]); g.lineCap = "round";
    g.beginPath(); g.moveTo(...mid(at));
    for (const p of f.path) g.lineTo(...mid(p));
    g.stroke(); g.setLineDash([]);
    g.beginPath(); g.arc(...mid(f.goal), c * 0.62, 0, 7); g.stroke();
  }
  body(g, (at[0] + 0.5) * c, (at[1] + 0.5) * c, c, f, color);
}

function sprite(g, k, x, y, c, color) {
  const dot = (dx, dy, r, fill) => { g.fillStyle = fill; g.beginPath(); g.arc(x + dx * c, y + dy * c, r * c, 0, 7); g.fill(); };
  if (k === THORN) {
    g.strokeStyle = color.wall; g.lineWidth = c * 0.09; g.lineCap = "round"; g.beginPath();
    for (const a of [0, 1, 2]) { const s = Math.sin(a * 1.047) * c * 0.32, t = Math.cos(a * 1.047) * c * 0.32; g.moveTo(x + c / 2 - t, y + c / 2 - s); g.lineTo(x + c / 2 + t, y + c / 2 + s); }
    g.stroke();
  } else if (k === HOME) {
    g.fillStyle = color.ink; g.beginPath();
    g.moveTo(x + c * 0.5, y + c * 0.12); g.lineTo(x + c * 0.92, y + c * 0.5); g.lineTo(x + c * 0.8, y + c * 0.5); g.lineTo(x + c * 0.8, y + c * 0.88);
    g.lineTo(x + c * 0.2, y + c * 0.88); g.lineTo(x + c * 0.2, y + c * 0.5); g.lineTo(x + c * 0.08, y + c * 0.5); g.fill();
    g.fillStyle = color.ground; g.fillRect(x + c * 0.42, y + c * 0.58, c * 0.16, c * 0.3);
  } else if (k >= BUSH && k <= UNSURE) {
    dot(0.32, 0.56, 0.22, color.leaf); dot(0.68, 0.56, 0.22, color.leaf); dot(0.5, 0.4, 0.26, color.leaf);
    const fruit = { [RED]: color.red, [PURPLE]: color.purple, [UNSURE]: color.soft }[k];
    if (fruit) { dot(0.36, 0.5, 0.13, fruit); dot(0.66, 0.46, 0.13, fruit); dot(0.52, 0.7, 0.13, fruit); }
  } else if (k === NOVEL) {
    g.fillStyle = color.ink; g.beginPath();
    for (let i = 0; i < 10; i++) { const r = (i % 2 ? 0.17 : 0.4) * c, a = i * 0.6283 - 1.5708; g.lineTo(x + c / 2 + Math.cos(a) * r, y + c / 2 + Math.sin(a) * r); }
    g.fill();
  }
}

/** الجسد: لون المخ، وعيناه تغمضان في النوم والإغماء. */
function body(g, x, y, c, f, color) {
  const r = c * 0.42, shut = f.asleep || f.fainted;
  g.fillStyle = color.field; g.strokeStyle = color.ink; g.lineWidth = Math.max(1.5, c * 0.09);
  g.beginPath(); g.arc(x, y, r, 0, 7); g.fill(); g.stroke();
  const look = { "شرق": [0.12, 0], "غرب": [-0.12, 0], "شمال": [0, -0.12], "جنوب": [0, 0.12] }[f.act] ?? [0, 0];
  for (const side of [-0.15, 0.15]) {
    const ex = x + (side + look[0]) * c, ey = y + (look[1] - 0.02) * c;
    g.beginPath();
    if (shut) { g.moveTo(ex - c * 0.08, ey); g.lineTo(ex + c * 0.08, ey); g.stroke(); }
    else { g.fillStyle = color.ink; g.arc(ex, ey, c * 0.07, 0, 7); g.fill(); }
  }
}
