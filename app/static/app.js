"use strict";
const $ = (id) => document.getElementById(id);
const el = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e; };
const svg = (tag, attrs = {}, text) => {
  const e = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  return e;
};
const fmt = (x, d = 1) => x === null || x === undefined ? "—" : x.toLocaleString("ja-JP", { minimumFractionDigits: d, maximumFractionDigits: d });
const yen = (x) => x === null || x === undefined ? "未入力" : `${fmt(x, 0)} 円`;
const span = (s) => s < 1 ? "1 秒未満" : s < 90 ? `約 ${Math.round(s)} 秒` : s < 5400 ? `約 ${Math.round(s / 60)} 分` : `約 ${fmt(s / 3600)} 時間`;

let meta, item = {}, kept = [], model = null, sim = null, turn = 0, timer = 0;

async function call(path, body) {
  let r;
  try {
    r = await fetch(path, body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  } catch { throw { reasons: ["画面のサーバーにつながりません。起動した窓を確かめてください"] }; }
  const x = await r.json();
  if (!r.ok) throw x;
  return x;
}

/* ===== 入力 ===== */
function build() {
  for (const [g, title] of Object.entries(meta.groups)) {
    const box = el("fieldset", {}, el("legend", { textContent: title }));
    for (const i of meta.items.filter((x) => x.group === g)) {
      const input = i.choices ? el("select") : el("input", { type: "number", min: i.lo, max: i.hi, step: "any" });
      if (i.choices) for (const [k, v] of Object.entries(i.choices)) input.append(new Option(v, k));
      else input.addEventListener("keydown", (e) => {            /* 上下の矢印は、決めた刻みで動かす */
        if (e.key !== "ArrowUp" && e.key !== "ArrowDown") return;
        e.preventDefault();
        const v = (Number(input.value) || 0) + (e.key === "ArrowUp" ? i.step : -i.step);
        input.value = Number(Math.min(i.hi, Math.max(i.lo, v)).toFixed(6)); changed();
      });
      input.id = `f_${i.key}`;
      const note = el("small", { id: `n_${i.key}` });
      input.setAttribute("aria-describedby", note.id);
      const long = i.choices && Object.values(i.choices).some((v) => v.length > 8);
      const row = el("label", { className: long ? "row wide" : "row", htmlFor: input.id }, el("span", { textContent: i.label }),
        i.choices ? input : el("div", { className: "num" }, input, el("i", { textContent: i.unit })), note);
      item[i.key] = { ...i, input, note, row };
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
  try { x = await call("api/model", s); } catch (e) { x = { error: e.reasons ?? ["計算できませんでした"] }; }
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
    i.note.textContent = off ?? (out ? `式を合わせた範囲 ${fit[0]}〜${fit[1]} の外です` : i.help);
    i.note.className = out ? "out" : "";
  }
}

/* ===== 結果 ===== */
function message(title, list, bad) {
  $("messages").append(el("div", { className: bad ? "msg bad" : "msg" }, el("div", { textContent: title }),
    el("ul", {}, ...list.map((t) => el("li", { textContent: t })))));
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
  if (m.error) message("入力を直してください", m.error, true);
  if (m.blockers?.length) message("この組み合わせは計算できません", m.blockers, true);
  if (ok && !m.inside) message("数理モデルの適用範囲の外です。モデルの値は、目安にもしないでください", m.outside_why);
  if (ok && m.out_of_fit.length) message("式の係数を合わせた範囲の外です。モデルの値は、確かめられていません", m.out_of_fit);
  if (ok && m.notes.length) message("注意", m.notes);
  if (ok && m.sim_blockers.length) message("シミュレーションはできません", m.sim_blockers);
  if (now?.state === "error") message("シミュレーションが終わりませんでした", [now.why], true);
  if (now?.state === "cancelled") message("中止しました", ["もう一度始める時は、初めからになります"]);
  if (sim && !now && (busy() || sim.state === "done")) message("条件が変わりました", [busy() ? "前の条件のシミュレーションが、まだ動いています" : "前の条件のシミュレーションの値は、出していません"]);

  const rows = [
    ["完了時間", m.hours, r?.fair_hours, (v) => `${fmt(v)} h`, r ? (r.fair_hours !== r.hours ? `元の値 ${fmt(r.hours)} h` : "割り戻しなし") : ""],
    ["箱が拠点に着くまで（最大）", m.dwell_h, r?.dwell_h, (v) => `${fmt(v, 2)} h`, r && r.dwell_h === null ? "個人差 0.10 の時だけ出せます" : ""],
  ];
  if (s.way === "hand" || s.way === "remote") rows.push(
    ["頼んだ箱の待ち（平均）", m.wait_s, r?.wait_s, (v) => `${fmt(v, 0)} s`, r && r.wait_s === null ? "頼んだ箱がありません" : ""],
    ["機械が運んだ箱の割合", m.share, r?.share, (v) => `${fmt(100 * v, 0)} %`, ""]);
  rows.push(["人の時間（全員の和）", m.cost?.person_h, r?.cost.person_h, (v) => `${fmt(v)} h`, ""],
    ["費用", ok ? money(m.cost, s, s.way) : undefined, r ? money(r.cost, s, s.way) : undefined, yen, ""]);
  $("result").tBodies[0].replaceChildren(...rows.map(([name, a, b, f, extra]) => {
    const both = typeof a === "number" && typeof b === "number" && b !== 0;
    const put = (v) => v === undefined || (v === null && f !== yen) ? "—" : f(v);
    return el("tr", {}, el("td", { textContent: name }), el("td", { textContent: put(a) }),
      el("td", {}, put(b), ...(extra ? [el("small", { textContent: extra })] : [])),
      el("td", { textContent: both ? `${a >= b ? "+" : "−"}${fmt(Math.abs(100 * (a - b) / b))} %` : "—" }));
  }));
  if (ok) {
    const lines = [`箱の数 ${m.crates}（${fmt(m.area_ha, 2)} ha）。完了 ${s.due_h} h・箱 ${s.hold_h} h の線を、数理モデルでは${m.keeps_line ? "守ります" : "守れません"}。`];
    const also = s.way === "hand" || s.way === "remote" ? `（頼んだ箱の待ち ${s.wait_s} s 以下も条件）` : "";
    if (m.need !== undefined) lines.push(m.need ? `この人数での必要台数: ${m.need} 台${also}` : `この人数では、線を守る台数がありません${also}。`);
    $("fee").append(...lines.map((t) => el("p", { textContent: t })));
    if (m.fee) $("fee").append(...feeText(m, s));
  }
  buttons();
}

function feeText(m, s) {
  const f = m.fee, head = el("p", { textContent: "許容利用料金（1 台 1 時間）" });
  if (f.yen === null) return [head, el("p", { className: "note", textContent: f.why })];
  const o = f.rival, out = [head, el("p", {}, el("strong", { textContent: `${fmt(f.yen, 0)} 円` }))];
  if (f.yen < 0) out.push(el("p", { textContent: "無料でも人力より高い設計です。" }));
  out.push(el("p", { className: "note", textContent: `相手: ${o.label}・摘む人 ${o.N} 人・${item.crate.choices[o.crate]}・拠点は${item.depot.choices[o.depot]}（完了 ${fmt(o.hours)} h、費用 ${yen(o.yen)}）。` +
    `使った線: 完了 ${s.due_h} h、箱 ${s.hold_h} h。必要台数 ${m.need} 台・完了 ${fmt(f.hours)} h で計算しました。` }));
  if (!f.inside) out.push(el("p", { className: "note", textContent: "必要台数での計算は、数理モデルの適用範囲の外です。" }));
  return out;
}

/* ===== 実行 ===== */
const busy = () => sim && (sim.state === "waiting" || sim.state === "running");

function buttons() {
  const can = model.hours !== undefined && !model.sim_blockers.length;
  $("run").disabled = !can || busy();
  $("run").textContent = can && !busy() ? `シミュレーションを実行（見込み ${span(model.sim_estimate_s)}）` : "シミュレーションを実行";
  $("run").title = "見込みの時間は、実際の 0.4〜2.4 倍ほど外れる事があります";
  $("cancel").hidden = !busy(); $("progress").hidden = !busy();
  $("keep").disabled = model.hours === undefined;
  if (busy()) {
    $("progress").firstChild.value = sim.share;
    $("progress").lastChild.textContent = sim.state === "waiting" ? "順番を待っています" : `拠点に届いた量 ${fmt(100 * sim.share, 0)} %・畑の時刻 ${fmt(sim.field_h)} h`;
  }
}

async function run() {
  const s = model.spec;
  try { sim = { key: simKey(s), spec: s, ...await call("api/sim", s) }; } catch (e) { sim = { key: simKey(s), spec: s, state: "error", why: (e.reasons ?? ["始められませんでした"]).join(" / ") }; }
  show(); follow();
}

async function follow() {
  while (busy()) {
    await new Promise((f) => setTimeout(f, 400));
    try { Object.assign(sim, await call(`api/sim/${sim.id}`)); } catch (e) { Object.assign(sim, { state: "error", why: (e.reasons ?? ["読めませんでした"]).join(" / ") }); }
    busy() ? buttons() : show();
  }
}

/* ===== 比較 ===== */
const COLS = [
  ["設計", (k) => k.spec.name], ["運搬手段", (k) => item.way.choices[k.spec.way]], ["摘む人", (k) => k.spec.N], ["台数", (k) => k.m.R],
  ["容器", (k) => item.crate.choices[k.spec.crate]], ["拠点", (k) => item.depot.choices[k.spec.depot]],
  ["完了 モデル [h]", (k) => k.m.hours, 1], ["完了 シミュレーション [h]", (k) => k.r?.fair_hours, 1], ["同 元の値 [h]", (k) => k.r?.hours, 1],
  ["費用 モデル [円]", (k) => money(k.m.cost, k.spec, k.spec.way), 0], ["費用 シミュレーション [円]", (k) => k.r ? money(k.r.cost, k.spec, k.spec.way) : undefined, 0],
  ["待ち モデル [s]", (k) => k.m.wait_s, 0], ["待ち シミュレーション [s]", (k) => k.r?.wait_s, 0],
  ["必要台数", (k) => k.m.need || undefined], ["許容利用料金 [円]", (k) => k.m.fee?.yen, 0],
  ["適用範囲", (k) => !k.m.inside ? "外" : k.m.out_of_fit.length ? "合わせた範囲の外" : "中"],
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
  $("compare").tHead.replaceChildren(el("tr", {}, ...COLS.map(([t]) => el("th", { textContent: t })), el("th")));
  $("compare").tBodies[0].replaceChildren(...kept.map((k, i) => {
    const off = el("button", { type: "button", textContent: "外す", ariaLabel: `${k.spec.name} を外す` });
    off.addEventListener("click", () => { kept.splice(i, 1); compare(); });
    return el("tr", {}, ...COLS.map(([, f, d]) => { const v = f(k); return el("td", { textContent: typeof v === "number" ? fmt(v, d ?? 0) : v ?? "—" }); }), el("td", {}, off));
  }));
  $("charts").replaceChildren(...(none ? [] : [chart("完了時間 [h]", 6, 7, 1), chart("費用 [円]", 9, 10, 0)]));
}

function chart(title, a, b, d) {
  const data = kept.map((k) => ({ name: k.spec.name, v: [COLS[a][1](k), COLS[b][1](k)] }));
  const max = Math.max(0, ...data.flatMap((x) => x.v).filter((v) => typeof v === "number"));
  const box = el("div", {}, el("h3", { textContent: title }));
  if (!max) { box.append(el("p", { className: "note", textContent: "料金が未入力なので、描く値がありません。" })); return box; }
  box.append(el("div", { className: "legend" }, el("span", {}, el("i", { className: "s1" }), "数理モデル"), el("span", {}, el("i", { className: "s2" }), "シミュレーション")));
  const X = 110, W = 460, R = 70, slot = 46, H = data.length * slot + 26, pic = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `${title}の比較。値は下の表にあります` });
  const raw = max / 4, mag = 10 ** Math.floor(Math.log10(raw)), step = [1, 2, 5, 10].find((q) => q * mag >= raw) * mag;
  const top = Math.ceil(max / step) * step, x = (v) => X + (W - X - R) * v / top;
  for (let t = 0; t <= top + step / 2; t += step) {
    pic.append(svg("line", { class: t ? "grid" : "base", x1: x(t), x2: x(t), y1: 2, y2: H - 22 }), svg("text", { class: "dim", x: x(t), y: H - 7, "text-anchor": "middle" }, top >= 10000 ? `${fmt(t / 10000, step < 10000 ? 1 : 0)}万` : fmt(t, step < 1 ? 1 : 0)));
  }
  data.forEach((row, i) => {
    const y = i * slot + 6, short = row.name.length > 8 ? `${row.name.slice(0, 7)}…` : row.name;
    pic.append(svg("text", { x: X - 8, y: y + 20, "text-anchor": "end" }, short));
    row.v.forEach((v, j) => {
      const yy = y + j * 16, w = typeof v === "number" ? x(v) - X : 0, q = Math.min(4, w);
      if (w) pic.append(svg("path", { class: `s${j + 1}`, d: `M${X} ${yy}h${w - q}q${q} 0 ${q} ${q}v${14 - 2 * q}q0 ${q} ${-q} ${q}h${q - w}z` }));
      pic.append(svg("text", { class: w ? "" : "dim", x: X + w + 5, y: yy + 11 }, w ? fmt(v, d) : j && !kept[i].r ? "未実行" : "未入力"));
      const hit = svg("rect", { class: "hit", x: X, y: yy - 1, width: W - X, height: 16 });
      hit.addEventListener("pointermove", (e) => tip(e, `${row.name}・${j ? "シミュレーション" : "数理モデル"}: ${w ? fmt(v, d) : "—"}`));
      hit.addEventListener("pointerleave", () => { $("tip").hidden = true; });
      pic.append(hit);
    });
  });
  box.append(pic);
  return box;
}

function tip(e, text) {
  const t = $("tip");
  t.textContent = text; t.hidden = false;
  t.style.left = `${Math.min(e.clientX + 12, innerWidth - t.offsetWidth - 8)}px`; t.style.top = `${e.clientY + 14}px`;
}

function download(name, text, type) {
  const a = el("a", { href: URL.createObjectURL(new Blob([text], { type })), download: name });
  a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

function csvText() {
  const inputs = Object.values(item).map((i) => [`入力: ${i.label}${i.unit ? ` [${i.unit}]` : ""}`, (k) => i.choices ? i.choices[k.spec[i.key]] : k.spec[i.key]]);
  const cell = (v) => {
    if (v === null || v === undefined) return "";
    let t = String(v);
    if (typeof v === "string" && /^[=+\-@\t\r]/.test(t)) t = `'${t}`;      /* 表計算ソフトで式として動かないように */
    return /[",\r\n]/.test(t) ? `"${t.replaceAll('"', '""')}"` : t;
  };
  const cols = [...COLS, ...inputs];
  return "\ufeff" + [cols.map(([t]) => cell(t)), ...kept.map((k) => cols.map(([, f]) => cell(f(k))))].map((r) => r.join(",")).join("\r\n") + "\r\n";
}

/* ===== YAML ===== */
function fileNote(text) { $("fileNote").textContent = text; $("fileNote").hidden = !text; }

async function load(file) {
  try {
    const x = await call("api/yaml/import", { text: await file.text() });
    fill(x.spec); fileNote(`${file.name} を読みました。` + (x.missing.length ? `書かれていない項目は、既定の値にしました: ${x.missing.join("、")}` : ""));
    changed();
  } catch (e) { fileNote(`${file.name} は読めません: ${(e.reasons ?? ["中身が違います"]).join(" / ")}`); }
}

async function start() {
  try { meta = await call("api/meta"); } catch (e) { message("始められませんでした", e.reasons, true); return; }
  build(); fill(meta.defaults);
  $("run").addEventListener("click", run);
  $("cancel").addEventListener("click", async () => { try { Object.assign(sim, await call(`api/sim/${sim.id}/cancel`, {})); } catch { /* 次の読み取りで分かる */ } show(); });
  $("keep").addEventListener("click", keep);
  $("clear").addEventListener("click", () => { kept = []; compare(); });
  $("csv").addEventListener("click", () => download("designs.csv", csvText(), "text/csv"));
  $("save").addEventListener("click", async () => {
    try { download("design.yaml", (await call("api/yaml/export", read())).text, "application/yaml"); fileNote(""); } catch (e) { fileNote(`書けません: ${e.reasons.join(" / ")}`); }
  });
  $("load").addEventListener("click", () => $("file").click());
  $("file").addEventListener("change", () => { if ($("file").files[0]) load($("file").files[0]); $("file").value = ""; });
  await update();
}
start();
