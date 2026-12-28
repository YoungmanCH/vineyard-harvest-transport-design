"use strict";
const $ = (id) => document.getElementById(id);
const el = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e; };
const svg = (tag, attrs = {}, text) => {
  const e = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  return e;
};
const fmt = (x, d = 1) => x === null || x === undefined ? "—" : x.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });

let meta, lang = "en", item = {}, kept = [], model = null, sim = null, turn = 0, timer = 0, note = [];

/* 文は全部、text.json の表から出す。サーバーが返す理由も { code, args } の形で来る（app/text.py の say と同じ決まり） */
function t(m, args) {
  const { code, args: a } = typeof m === "string" ? { code: m, args: args ?? {} } : m;
  return meta.text[code][lang].replace(/\{(\w+)\}/g, (_, k) => {
    const v = a[k];
    return v !== null && typeof v === "object" ? t(v) : String(v ?? "");
  }).replace(/ {2,}/g, " ");
}
const choice = (key, v) => t(`choice.${key}.${v || "none"}`);
const yen = (x) => x === null || x === undefined ? t("value.no_fee") : t("value.yen", { n: fmt(x, 0) });
const span = (s) => s < 1 ? t("span.under") : s < 90 ? t("span.s", { n: Math.round(s) }) : s < 5400 ? t("span.min", { n: Math.round(s / 60) }) : t("span.h", { n: fmt(s / 3600) });

async function call(path, body) {
  let r;
  try {
    r = await fetch(path, body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  } catch { throw { reasons: [{ code: "error.offline", args: {} }] }; }
  const x = await r.json();
  if (!r.ok) throw x;
  return x;
}

/* ===== 言葉 ===== */
function firstLang() {
  let saved = null;
  try { saved = localStorage.getItem("lang"); } catch { /* 覚えられないブラウザでは、毎回ブラウザの設定に合わせる */ }
  if (saved in meta.languages) return saved;
  return Object.keys(meta.languages).find((l) => navigator.language.toLowerCase().startsWith(l)) ?? "en";
}

function setLang(l) {                                        /* 入力の値と計算の結果には触らず、文だけを替える */
  lang = l;
  document.documentElement.lang = l;
  document.title = t("app.title");
  $("lang").lastChild.value = l;
  for (const e of document.querySelectorAll("[data-t]")) e.textContent = t(e.dataset.t);
  for (const e of document.querySelectorAll("[data-t-label]")) e.setAttribute("aria-label", t(e.dataset.tLabel));
  for (const e of document.querySelectorAll("[data-t-title]")) e.title = t(e.dataset.tTitle);
  for (const [k, i] of Object.entries(item)) {
    if (!i.choices) continue;
    for (const o of i.input.options) o.textContent = choice(k, o.value);
    const long = i.choices.some((c) => [...choice(k, c)].reduce((n, x) => n + (x > "\u00ff" ? 2 : 1), 0) > 16);
    i.row.classList.toggle("wide", long);
  }
  showNote();
  if (model) { notes(model.spec); show(); compare(); }
}

/* ===== 入力 ===== */
function build() {
  const pick = el("select");
  for (const [k, v] of Object.entries(meta.languages)) { const o = new Option(v, k); o.lang = k; pick.append(o); }
  pick.addEventListener("change", () => {
    try { localStorage.setItem("lang", pick.value); } catch { /* 覚えられなくても、替えるだけは替える */ }
    setLang(pick.value);
  });
  $("lang").querySelector("select").replaceWith(pick);
  for (const g of meta.groups) {
    const title = el("legend"), box = el("fieldset", {}, title);
    title.dataset.t = `group.${g}`;
    for (const i of meta.items.filter((x) => x.group === g)) {
      const input = i.choices ? el("select") : el("input", { type: "number", min: i.lo, max: i.hi, step: "any" });
      if (i.choices) for (const k of i.choices) input.append(new Option("", k));
      else input.addEventListener("keydown", (e) => {            /* 上下の矢印は、決めた刻みで動かす */
        if (e.key !== "ArrowUp" && e.key !== "ArrowDown") return;
        e.preventDefault();
        const v = (Number(input.value) || 0) + (e.key === "ArrowUp" ? i.step : -i.step);
        input.value = Number(Math.min(i.hi, Math.max(i.lo, v)).toFixed(6)); changed();
      });
      input.id = `f_${i.key}`;
      const hint = el("small", { id: `n_${i.key}` }), name = el("span"), unit = el("i");
      input.setAttribute("aria-describedby", hint.id);
      name.dataset.t = `item.${i.key}`; unit.dataset.t = `unit.${i.unit}`;
      const row = el("label", { className: "row", htmlFor: input.id }, name, i.choices ? input : el("div", { className: "num" }, input, unit), hint);
      item[i.key] = { ...i, input, note: hint, row };
      input.addEventListener("input", () => changed(i.key));
      box.append(row);
    }
    $("form").append(box);
  }
  $("form").addEventListener("submit", (e) => e.preventDefault());
  $("name").addEventListener("input", () => changed());
}

function fill(s) {
  $("name").value = s.name;
  for (const [k, i] of Object.entries(item)) i.input.value = s[k] ?? "";
}

function read() {
  const s = { name: $("name").value };
  for (const [k, i] of Object.entries(item)) {
    const v = i.input.value;
    s[k] = i.choices ? v : v.trim() === "" ? null : Number(v);
  }
  return s;
}

const simKey = (s) => JSON.stringify(Object.entries(s).filter(([k]) => k !== "name" && !meta.cost_keys.includes(k)));

function changed(key) {
  if (key === "training") {                                  /* 仕立てを変えて畝間が範囲の外に出たら、その仕立ての基準へ */
    const [lo, hi] = meta.spacing_fit[item.training.input.value], v = Number(item.spacing.input.value);
    if (v < lo || v > hi) item.spacing.input.value = item.training.input.value === "vsp" ? 2.5 : 4;
  }
  if (key === "way" && item.way.input.value === "self2") item.crate.input.value = "kg10";
  clearTimeout(timer);
  timer = setTimeout(update, 120);
}

async function update() {
  const mine = ++turn, s = read();
  let x;
  try { x = await call("api/model", s); } catch (e) { x = { error: e.reasons ?? [{ code: "error.failed", args: {} }] }; }
  if (mine !== turn) return;                                  /* 後から入れた値の結果だけを出す */
  model = { spec: s, ...x };
  notes(s); show();
}

function notes(s) {
  for (const [k, i] of Object.entries(item)) {
    const off = model.unused?.[k];
    if (model.unused) { i.input.disabled = Boolean(off); i.row.classList.toggle("off", Boolean(off)); }
    const fit = k === "spacing" ? meta.spacing_fit[s.training] : i.fit, v = s[k];
    const out = !i.choices && fit && !off && v !== null && (v < fit[0] || v > fit[1]);
    i.note.textContent = off ? t(off) : out ? t("fit.note", { lo: fit[0], hi: fit[1] }) : `help.${k}` in meta.text ? t(`help.${k}`) : "";
    i.note.className = out ? "out" : "";
  }
}

/* ===== 結果 ===== */
function message(title, list, bad) {
  $("messages").append(el("div", { className: bad ? "msg bad" : "msg" }, el("div", { textContent: t(title) }),
    el("ul", {}, ...list.map((m) => el("li", { textContent: t(m) })))));
}

const money = (c, s, way) => {                               /* 料金だけを後で変えても、シミュレーションの費用が合うように、係数から出す */
  if (!c) return undefined;
  const fee = way.startsWith("self") ? 0 : way === "handcart" ? s.fee_handcart : way.startsWith("cart") ? s.fee_cart : s.fee_robot;
  return fee === null ? null : s.wage * c.person_h + fee * c.machine_h;
};

const current = () => sim && sim.key === simKey(model.spec) ? sim : null;

function show() {
  const m = model, ok = m.hours !== undefined, now = current(), r = now?.state === "done" ? now.result : null, s = m.spec;
  $("messages").replaceChildren(); $("fee").replaceChildren();
  if (m.error) message("msg.fix", m.error, true);
  if (m.blockers?.length) message("msg.blocked", m.blockers, true);
  if (ok && !m.inside) message("msg.outside", m.outside_why);
  if (ok && m.out_of_fit.length) message("msg.fit", m.out_of_fit);
  if (ok && m.notes.length) message("msg.note", m.notes);
  if (ok && m.sim_blockers.length) message("msg.no_sim", m.sim_blockers);
  if (now?.state === "error") message("msg.failed", [now.why], true);
  if (now?.state === "cancelled") message("msg.cancelled", ["msg.cancelled_text"]);
  if (sim && !now && (busy() || sim.state === "done")) message("msg.changed", [busy() ? "msg.old_running" : "msg.old_hidden"]);

  const h = (d) => (v) => t("value.h", { n: fmt(v, d) });
  const rows = [
    ["hours", m.hours, r?.fair_hours, h(1), r ? (r.fair_hours !== r.hours ? t("value.raw", { n: fmt(r.hours) }) : t("value.no_correction")) : ""],
    ["dwell", m.dwell_h, r?.dwell_h, h(2), r && r.dwell_h === null ? t("value.no_dwell") : ""],
  ];
  if (s.way === "hand" || s.way === "remote") rows.push(
    ["wait", m.wait_s, r?.wait_s, (v) => t("value.s", { n: fmt(v, 0) }), r && r.wait_s === null ? t("value.no_calls") : ""],
    ["share", m.share, r?.share, (v) => t("value.percent", { n: fmt(100 * v, 0) }), ""]);
  rows.push(["person", m.cost?.person_h, r?.cost.person_h, h(1), ""],
    ["cost", ok ? money(m.cost, s, s.way) : undefined, r ? money(r.cost, s, s.way) : undefined, yen, ""]);
  $("result").tBodies[0].replaceChildren(...rows.map(([name, a, b, f, extra]) => {
    const both = typeof a === "number" && typeof b === "number" && b !== 0;
    const put = (v) => v === undefined || (v === null && f !== yen) ? "—" : f(v);
    return el("tr", {}, el("td", { textContent: t(`row.${name}`) }), el("td", { textContent: put(a) }),
      el("td", {}, put(b), ...(extra ? [el("small", { textContent: extra })] : [])),
      el("td", { textContent: both ? `${a >= b ? "+" : "−"}${fmt(Math.abs(100 * (a - b) / b))} %` : "—" }));
  }));
  if (ok) {
    const lines = [t(m.keeps_line ? "line.keeps" : "line.breaks", { n: m.crates, ha: fmt(m.area_ha, 2), due: s.due_h, hold: s.hold_h })];
    if (m.need !== undefined) lines.push(m.need ? t("need.some", { n: m.need }) : t("need.none"));
    if (m.need !== undefined && (s.way === "hand" || s.way === "remote")) lines.push(t("need.wait", { n: s.wait_s }));
    $("fee").append(...lines.map((x) => el("p", { textContent: x })));
    if (m.fee) $("fee").append(...feeText(m, s));
  }
  buttons();
}

function feeText(m, s) {
  const f = m.fee, head = el("p", { textContent: t("fee.title") });
  if (f.yen === null) return [head, el("p", { className: "note", textContent: t(f.why) })];
  const o = f.rival, out = [head, el("p", {}, el("strong", { textContent: yen(f.yen) }))];
  if (f.yen < 0) out.push(el("p", { textContent: t("fee.negative") }));
  out.push(el("p", { className: "note", textContent: t("fee.rival", { way: choice("way", o.way), n: o.N, crate: choice("crate", o.crate),
    depot: choice("depot", o.depot), hours: fmt(o.hours), yen: yen(o.yen), due: s.due_h, hold: s.hold_h, need: m.need, own: fmt(f.hours) }) }));
  if (!f.inside) out.push(el("p", { className: "note", textContent: t("fee.outside") }));
  return out;
}

/* ===== 実行 ===== */
const busy = () => sim && (sim.state === "waiting" || sim.state === "running");

function buttons() {
  const can = model.hours !== undefined && !model.sim_blockers.length;
  $("run").disabled = !can || busy();
  $("run").textContent = can && !busy() ? t("button.run_estimate", { time: span(model.sim_estimate_s) }) : t("button.run");
  $("cancel").hidden = !busy(); $("progress").hidden = !busy();
  $("keep").disabled = model.hours === undefined;
  if (busy()) {
    $("progress").firstChild.value = sim.share;
    $("progress").lastChild.textContent = sim.state === "waiting" ? t("progress.waiting") : t("progress.running", { share: fmt(100 * sim.share, 0), h: fmt(sim.field_h) });
  }
}

async function run() {
  const s = model.spec;
  try { sim = { key: simKey(s), spec: s, ...await call("api/sim", s) }; } catch (e) { sim = { key: simKey(s), spec: s, state: "error", why: e.reasons?.[0] ?? { code: "error.failed", args: {} } }; }
  show(); follow();
}

async function follow() {
  while (busy()) {
    await new Promise((f) => setTimeout(f, 400));
    try { Object.assign(sim, await call(`api/sim/${sim.id}`)); } catch (e) { Object.assign(sim, { state: "error", why: e.reasons?.[0] ?? { code: "error.failed", args: {} } }); }
    busy() ? buttons() : show();
  }
}

/* ===== 比較 ===== */
const COLS = [                                                /* 見出しは text.json の table.<名前> */
  ["name", (k) => k.spec.name], ["way", (k) => choice("way", k.spec.way)], ["N", (k) => k.spec.N], ["R", (k) => k.m.R],
  ["crate", (k) => choice("crate", k.spec.crate)], ["depot", (k) => choice("depot", k.spec.depot)],
  ["hours_model", (k) => k.m.hours, 1], ["hours_sim", (k) => k.r?.fair_hours, 1], ["hours_raw", (k) => k.r?.hours, 1],
  ["cost_model", (k) => money(k.m.cost, k.spec, k.spec.way), 0], ["cost_sim", (k) => k.r ? money(k.r.cost, k.spec, k.spec.way) : undefined, 0],
  ["wait_model", (k) => k.m.wait_s, 0], ["wait_sim", (k) => k.r?.wait_s, 0],
  ["need", (k) => k.m.need || undefined], ["fee", (k) => k.m.fee?.yen, 0],
  ["range", (k) => t(!k.m.inside ? "range.out" : k.m.out_of_fit.length ? "range.unfit" : "range.in")],
];

function keep() {
  const now = current(), r = now?.state === "done" ? now.result : null;
  kept.push({ spec: model.spec, m: model, r });
  const n = $("name").value.match(/^(.*?)(\d+)$/);
  if (n) $("name").value = n[1] + (Number(n[2]) + 1);
  compare(); changed();
}

function compare() {
  const none = !kept.length;
  $("empty").hidden = !none; $("compare").hidden = none; $("csv").disabled = $("clear").disabled = none;
  $("compare").tHead.replaceChildren(el("tr", {}, ...COLS.map(([c]) => el("th", { textContent: t(`table.${c}`) })), el("th")));
  $("compare").tBodies[0].replaceChildren(...kept.map((k, i) => {
    const off = el("button", { type: "button", textContent: t("button.remove"), ariaLabel: t("button.remove_one", { name: k.spec.name }) });
    off.addEventListener("click", () => { kept.splice(i, 1); compare(); });
    return el("tr", {}, ...COLS.map(([, f, d]) => { const v = f(k); return el("td", { textContent: typeof v === "number" ? fmt(v, d ?? 0) : v ?? "—" }); }), el("td", {}, off));
  }));
  $("charts").replaceChildren(...(none ? [] : [chart(t("chart.hours"), 6, 7, 1), chart(t("chart.cost"), 9, 10, 0)]));
}

function chart(title, a, b, d) {
  const data = kept.map((k) => ({ name: k.spec.name, v: [COLS[a][1](k), COLS[b][1](k)] }));
  const max = Math.max(0, ...data.flatMap((x) => x.v).filter((v) => typeof v === "number"));
  const box = el("div", {}, el("h3", { textContent: title }));
  if (!max) { box.append(el("p", { className: "note", textContent: t("chart.no_fee") })); return box; }
  box.append(el("div", { className: "legend" }, el("span", {}, el("i", { className: "s1" }), t("col.model")), el("span", {}, el("i", { className: "s2" }), t("col.sim"))));
  const X = 110, W = 460, R = 70, slot = 46, H = data.length * slot + 26, pic = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": t("chart.label", { title }) });
  const raw = max / 4, mag = 10 ** Math.floor(Math.log10(raw)), step = [1, 2, 5, 10].find((q) => q * mag >= raw) * mag;
  const top = Math.ceil(max / step) * step, x = (v) => X + (W - X - R) * v / top;
  const big = Number(t("axis.divisor"));
  for (let v = 0; v <= top + step / 2; v += step) {
    pic.append(svg("line", { class: v ? "grid" : "base", x1: x(v), x2: x(v), y1: 2, y2: H - 22 }), svg("text", { class: "dim", x: x(v), y: H - 7, "text-anchor": "middle" },
      top >= 10000 ? t("axis.big", { n: fmt(v / big, step < big ? 1 : 0) }) : fmt(v, step < 1 ? 1 : 0)));
  }
  data.forEach((row, i) => {
    const y = i * slot + 6, short = row.name.length > 8 ? `${row.name.slice(0, 7)}…` : row.name;
    pic.append(svg("text", { x: X - 8, y: y + 20, "text-anchor": "end" }, short));
    row.v.forEach((v, j) => {
      const yy = y + j * 16, w = typeof v === "number" ? x(v) - X : 0, q = Math.min(4, w);
      if (w) pic.append(svg("path", { class: `s${j + 1}`, d: `M${X} ${yy}h${w - q}q${q} 0 ${q} ${q}v${14 - 2 * q}q0 ${q} ${-q} ${q}h${q - w}z` }));
      pic.append(svg("text", { class: w ? "" : "dim", x: X + w + 5, y: yy + 11 }, w ? fmt(v, d) : j && !kept[i].r ? t("value.not_run") : t("value.no_fee")));
      const hit = svg("rect", { class: "hit", x: X, y: yy - 1, width: W - X, height: 16 });
      hit.addEventListener("pointermove", (e) => tip(e, t("chart.tip", { name: row.name, series: t(j ? "col.sim" : "col.model"), value: w ? fmt(v, d) : "—" })));
      hit.addEventListener("pointerleave", () => { $("tip").hidden = true; });
      pic.append(hit);
    });
  });
  box.append(pic);
  return box;
}

function tip(e, text) {
  const box = $("tip");
  box.textContent = text; box.hidden = false;
  box.style.left = `${Math.min(e.clientX + 12, innerWidth - box.offsetWidth - 8)}px`; box.style.top = `${e.clientY + 14}px`;
}

function download(name, text, type) {
  const a = el("a", { href: URL.createObjectURL(new Blob([text], { type })), download: name });
  a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

function csvText() {
  const inputs = Object.values(item).map((i) => [t(`unit.${i.unit}`) ? "csv.input_unit" : "csv.input", (k) => i.choices ? choice(i.key, k.spec[i.key]) : k.spec[i.key], i]);
  const cell = (v) => {
    if (v === null || v === undefined) return "";
    let x = String(v);
    if (typeof v === "string" && /^[=+\-@\t\r]/.test(x)) x = `'${x}`;      /* 表計算ソフトで式として動かないように */
    return /[",\r\n]/.test(x) ? `"${x.replaceAll('"', '""')}"` : x;
  };
  const cols = [...COLS.map(([c, f]) => [t(`table.${c}`), f]), ...inputs.map(([c, f, i]) => [t(c, { label: t(`item.${i.key}`), unit: t(`unit.${i.unit}`) }), f])];
  return "\ufeff" + [cols.map(([c]) => cell(c)), ...kept.map((k) => cols.map(([, f]) => cell(f(k))))].map((r) => r.join(",")).join("\r\n") + "\r\n";
}

/* ===== YAML ===== */
function showNote() { $("fileNote").textContent = note.map((f) => f()).join(" "); $("fileNote").hidden = !note.length; }
const setNote = (...list) => { note = list; showNote(); };    /* 言葉を替えた時に出し直せるように、文を作る手順で覚える */
const why = (e) => () => (e.reasons ?? [{ code: "error.failed", args: {} }]).map((m) => t(m)).join(t("list.reason_sep"));

async function load(file) {
  try {
    const x = await call("api/yaml/import", { text: await file.text() });
    fill(x.spec);
    setNote(() => t("file.read", { file: file.name }), ...(x.missing.length ? [() => t("file.missing", { items: x.missing.map((k) => t(`item.${k}`)).join(t("list.sep")) })] : []));
    changed();
  } catch (e) { setNote(() => t("file.bad", { file: file.name, why: why(e)() })); }
}

async function start() {
  try { meta = await call("api/meta"); } catch { $("offline").hidden = false; return; }
  build(); fill(meta.defaults); setLang(firstLang());
  $("run").addEventListener("click", run);
  $("cancel").addEventListener("click", async () => { try { Object.assign(sim, await call(`api/sim/${sim.id}/cancel`, {})); } catch { /* 次の読み取りで分かる */ } show(); });
  $("keep").addEventListener("click", keep);
  $("clear").addEventListener("click", () => { kept = []; compare(); });
  $("csv").addEventListener("click", () => download("designs.csv", csvText(), "text/csv"));
  $("save").addEventListener("click", async () => {
    try { download("design.yaml", (await call("api/yaml/export", read())).text, "application/yaml"); setNote(); } catch (e) { setNote(() => t("file.no_save", { why: why(e)() })); }
  });
  $("load").addEventListener("click", () => $("file").click());
  $("file").addEventListener("change", () => { if ($("file").files[0]) load($("file").files[0]); $("file").value = ""; });
  await update();
}
start();
