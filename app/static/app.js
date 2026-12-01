/* Retention Risk front end: routing, college lookup, what-if simulator, watchlist, evidence. */
(() => {
"use strict";
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const store = { get(k, d) { try { const v = localStorage.getItem(k); return v == null ? d : JSON.parse(v); } catch { return d; } },
                set(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch {} } };

/* ------------------------------------------------------------ formatting */
const pct = (v, d = 1) => v == null ? "—" : (v * 100).toFixed(d) + "%";
const pts = (v, d = 1) => v == null ? "—" : (v * 100).toFixed(d) + " pts";
const signedPts = (v, d = 1) => v == null ? "—" : (v >= 0 ? "+" : "−") + Math.abs(v * 100).toFixed(d);
const money = v => v == null ? "—" : "$" + Math.round(v).toLocaleString("en-US");
const int = v => v == null ? "—" : Math.round(v).toLocaleString("en-US");
const f3 = v => v == null ? "—" : v.toFixed(3);
const f2 = v => v == null ? "—" : v.toFixed(2);
const CONTROL = {1: "Public", 2: "Private nonprofit", 3: "Private for-profit"};
const GROUPS = {admissions: "Admissions", cost_spending: "Cost & spending", student_mix: "Student mix",
                demographics: "Demographics", institution_type: "Institution type"};
const GROUP_COLORS = {admissions: "var(--blue)", cost_spending: "var(--accent)", student_mix: "var(--warn)",
                      demographics: "var(--faint)", institution_type: "var(--risk)"};

const S = { meta: null, colleges: [], byId: new Map(), results: null, fmeta: {},
            ratio: store.get("rr-ratio", 3), current: null,
            wi: { base: null, values: null, label: "a typical training college", loadedId: null, last: null },
            wl: { page: 0, sort: "p_at_risk", asc: false, q: "", state: "", control: "", flagged: true } };
const thr = () => 1 / (1 + S.ratio);

function fmtFeature(name, v) {
  const m = S.fmeta[name];
  if (v == null) return "Not reported";
  switch (m.kind) {
    case "share": return pct(v);
    case "money": return money(v);
    case "count": return int(v);
    case "sat": return int(v);
    case "flag": return v >= 1 ? "Yes" : "No";
    case "category": return (m.options || {})[String(Math.round(v))] || String(v);
    default: return String(v);
  }
}

async function api(path, opts) {
  const r = await fetch(path, opts);
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).error || r.statusText);
  return r.json();
}

/* redraw charts on resize */
const redraws = new Map();
let rzT;
window.addEventListener("resize", () => { clearTimeout(rzT); rzT = setTimeout(() => redraws.forEach(fn => { try { fn(); } catch {} }), 150); });
function draw(key, fn) { redraws.set(key, fn); fn(); }

/* ------------------------------------------------------------ theme */
function initTheme() {
  const saved = store.get("rr-theme", null);
  if (saved) document.documentElement.dataset.theme = saved;
  $("#themeBtn").addEventListener("click", () => {
    const dark = document.documentElement.dataset.theme ? document.documentElement.dataset.theme === "dark"
      : matchMedia("(prefers-color-scheme: dark)").matches;
    document.documentElement.dataset.theme = dark ? "light" : "dark";
    store.set("rr-theme", document.documentElement.dataset.theme);
    redraws.forEach(fn => fn());
  });
}

/* ------------------------------------------------------------ router */
const VIEWS = ["overview", "lookup", "whatif", "watchlist", "evidence"];
function route() {
  let h = location.hash.slice(1) || "overview", view = h, anchor = null;
  if (h.startsWith("college-")) { view = "lookup"; openCollege(+h.slice(8)); }
  else if (h.startsWith("ev-")) { view = "evidence"; anchor = h; }
  if (!VIEWS.includes(view)) view = "overview";
  VIEWS.forEach(v => { $("#view-" + v).hidden = v !== view; });
  $$(".tabs a").forEach(a => { if (a.dataset.view === view) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current"); });
  if (view === "lookup" && !S.current && !h.startsWith("college-")) openCollege(defaultCollege());
  if (view === "whatif" && !S.wi.values) startWhatIf(null);
  if (anchor) requestAnimationFrame(() => document.getElementById(anchor)?.scrollIntoView());
  else window.scrollTo({ top: 0 });
  requestAnimationFrame(() => redraws.forEach(fn => { try { fn(); } catch {} }));
}

/* ------------------------------------------------------------ overview */
function renderOverview() {
  const t = Object.fromEntries(S.results.test_final.map(r => [r.metric, r]));
  const main = S.colleges.filter(c => c.source !== "outside cohort");
  const flagged = main.filter(c => c.p_at_risk > thr()).length;
  const mean = S.meta.summary.mean_retention, out = Math.round((1 - mean) * 30);
  $("#kpiPanel").innerHTML = `
    <div class="k-title"><span class="eyebrow">Checked on 348 colleges the model never saw</span></div>
    <div class="kpi"><span class="eyebrow">Typical error</span><span class="v num">${pts(t.MAE.value)}</span>
      <span class="d">95% CI ${pts(t.MAE["ci low"])} to ${pts(t.MAE["ci high"])}</span></div>
    <div class="kpi"><span class="eyebrow">Ranks at-risk colleges</span><span class="v num">${f3(t["ROC-AUC"].value)}</span>
      <span class="d">ROC-AUC · 0.5 is a coin flip</span></div>
    <div class="kpi"><span class="eyebrow">Variance explained</span><span class="v num">${f2(t.R2.value)}</span>
      <span class="d">R² on retention rate</span></div>
    <div class="kpi"><span class="eyebrow">Flagged now</span><span class="v num">${flagged.toLocaleString()}</span>
      <span class="d">of ${main.length.toLocaleString()} colleges at a ${S.ratio}× cost ratio</span></div>
    <div class="kpi-dots" aria-hidden="true">${Array.from({length: 30}, (_, i) => `<i class="${i >= 30 - out ? "out" : ""}"></i>`).join("")}</div>
    <div class="kpi" style="grid-column:1/-1"><span class="d">Average first-year retention in the cohort is ${pct(mean)}: for every 30 first-year students, about ${out} do not come back.</span></div>`;

  const h = S.meta.summary.hist, cut = S.meta.config.at_risk_cutoff;
  draw("hist", () => Charts.histogram($("#histChart"), h.counts, h.edges, { cut,
    markers: [{ x: cut, label: `At-risk cut-off ${pct(cut)}`, anchor: "end", dash: "4 3" },
              { x: S.meta.summary.median_retention, label: `Median ${pct(S.meta.summary.median_retention)}` }] }));
  $("#histNote").textContent = `${S.meta.summary.n_colleges.toLocaleString()} four-year colleges. The coral bars are the bottom quarter of training colleges (retention ${pct(cut, 1)} or lower), which the classifier tries to flag.`;

  const imp = S.results.e5_importance.filter(r => r.task === "regression").slice(0, 8);
  draw("ovImp", () => Charts.barsH($("#ovImportance"), imp.map(r => ({ label: S.fmeta[r.feature].label, value: r.importance,
    color: GROUP_COLORS[r.group] })), { fmt: v => "+" + (v * 100).toFixed(2) + " pts", tick: v => (v * 100).toFixed(1), labelW: 210 }));
}

/* ------------------------------------------------------------ search */
function searchColleges(q, limit = 12) {
  const toks = q.toLowerCase().split(/\s+/).filter(Boolean);
  if (!toks.length) return [];
  const out = [];
  for (const c of S.colleges) {
    const hay = c._hay;
    if (toks.every(t => hay.includes(t))) {
      const name = c.name.toLowerCase();
      out.push([name.startsWith(toks[0]) ? 0 : name.includes(toks[0]) ? 1 : 2, c]);
    }
  }
  return out.sort((a, b) => a[0] - b[0] || a[1].name.localeCompare(b[1].name)).slice(0, limit).map(x => x[1]);
}

function initSearch() {
  const input = $("#searchInput"), list = $("#searchResults");
  let items = [], sel = -1;
  const paint = () => {
    list.innerHTML = items.map((c, i) => `<li role="option" data-id="${c.id}" aria-selected="${i === sel}">
      <span>${esc(c.name)}</span><small>${esc(c.city)}, ${esc(c.state)}</small></li>`).join("") ||
      `<li aria-disabled="true"><span>No college matches “${esc(input.value)}”</span></li>`;
    list.hidden = !input.value.trim();
  };
  input.addEventListener("input", () => { items = searchColleges(input.value); sel = items.length ? 0 : -1; paint(); });
  input.addEventListener("keydown", e => {
    if (e.key === "ArrowDown") { sel = Math.min(items.length - 1, sel + 1); paint(); e.preventDefault(); }
    else if (e.key === "ArrowUp") { sel = Math.max(0, sel - 1); paint(); e.preventDefault(); }
    else if (e.key === "Enter" && items[sel]) { pick(items[sel].id); }
    else if (e.key === "Escape") { list.hidden = true; }
  });
  list.addEventListener("mousedown", e => { const li = e.target.closest("li[data-id]"); if (li) pick(+li.dataset.id); });
  input.addEventListener("blur", () => setTimeout(() => list.hidden = true, 120));
  function pick(id) { list.hidden = true; input.value = ""; location.hash = "college-" + id; }
}

function defaultCollege() {
  const pick = S.colleges.filter(c => c.source === "test set" && c.p_at_risk > 0.5 && c.undergrads > 2000)
    .sort((a, b) => b.undergrads - a.undergrads)[0];
  return (pick || S.colleges[0]).id;
}

/* ------------------------------------------------------------ college profile */
function retbar(actual, pred) {
  const lo = 0.2, hi = 1.0, P = v => Math.max(0, Math.min(100, (v - lo) / (hi - lo) * 100));
  const cut = S.meta.config.at_risk_cutoff;
  return `<div class="retbar" style="--cut:${P(cut)}%">
    <div class="track"></div>
    ${actual != null ? `<div class="mk actual" style="left:${P(actual)}%"><i></i><span>Actual ${pct(actual)}</span></div>` : ""}
    <div class="mk pred" style="left:${P(pred)}%"><i></i><span>Predicted ${pct(pred)}</span></div>
  </div>
  <div class="gauge-legend"><span>20%</span><span>Coral zone: bottom quarter (≤ ${pct(cut)})</span><span>100%</span></div>`;
}

function gauge(p) {
  const t = thr();
  return `<div class="gauge">
    <div class="gauge-bar" title="Flag threshold ${pct(t, 0)}"><b style="width:${(p * 100).toFixed(1)}%"></b><u style="left:${(t * 100).toFixed(1)}%"></u></div>
    <div class="gauge-legend"><span>0%</span><span>Flag line ${pct(t, 0)} (${S.ratio}× cost ratio)</span><span>100%</span></div></div>`;
}

function driversHTML(drivers, n = 8) {
  const top = drivers.slice(0, n);
  if (!top.length || Math.abs(top[0].effect) < 0.0005)
    return `<p class="note">Every input equals a typical training college, so nothing pushes the prediction up or down yet. Move a slider to see what changes it.</p>`;
  const mx = Math.max(0.005, ...top.map(d => Math.abs(d.effect)));
  return `<div class="drivers">${top.map(d => {
    const w = Math.abs(d.effect) / mx * 50;
    return `<div class="drv" title="${esc(d.label)}: ${esc(fmtFeature(d.feature, d.value))} (typical ${esc(fmtFeature(d.feature, d.baseline))})">
      <span class="name">${esc(d.label)} <small>${esc(fmtFeature(d.feature, d.value))}</small></span>
      <span class="bar"><b class="${d.effect >= 0 ? "pos" : "neg"}" style="width:${w.toFixed(1)}%"></b></span>
      <span class="val">${signedPts(d.effect)}</span></div>`;
  }).join("")}</div>
  <div class="drv-legend"><span>lowers retention</span><span>raises</span></div>`;
}

async function openCollege(id) {
  const el = $("#profile");
  if (!S.byId.has(id)) { el.innerHTML = `<div class="panel"><p>No college with ID ${esc(id)} in the cohort. Try the search box.</p></div>`; return; }
  S.current = id;
  el.innerHTML = `<div class="loading"><span class="spinner"></span>Loading…</div>`;
  let d;
  try { d = await api("/api/college/" + id); } catch (e) { el.innerHTML = `<div class="panel"><p>Could not load this college: ${esc(e.message)}</p></div>`; return; }
  if (S.current !== id) return;
  const c = d.college, flag = c.p_at_risk > thr();
  const err = c.retention != null ? c.pred_retention - c.retention : null;
  const sourceNote = {
    "cross-validated": "This college was in the training set, so its prediction comes from cross-validation: a model that never saw it during training.",
    "test set": "This college is in the held-out test set. The final model never saw it while training.",
    "outside cohort": "Its reported retention is exactly 0% or 100%, so it was left out of training. Treat the prediction with care."
  }[c.source];
  const statusPill = flag ? `<span class="pill risk">Flagged at risk</span>` : `<span class="pill ok">Not flagged</span>`;
  const truth = c.source === "outside cohort" ? "" : c.at_risk ? `<span class="pill warn">Actually in the bottom quarter</span>` : `<span class="pill neutral">Actually above the bottom quarter</span>`;
  const facts = Object.keys(GROUPS).map(g => S.meta.groups[g].map(f =>
    `<div><dt>${esc(S.fmeta[f].label)}</dt><dd>${esc(fmtFeature(f, d.features[f]))}</dd></div>`).join("")).join("");
  el.innerHTML = `<div class="profile">
    <div class="profile-main">
      <div class="p-head">
        <h2>${esc(c.name)}</h2>
        <div class="chips">
          <span class="chip">${esc(c.city)}, ${esc(c.state)}</span><span class="chip">${esc(CONTROL[c.control] || "")}</span>
          <span class="chip">${int(c.undergrads)} undergraduates</span>${c.region ? `<span class="chip">${esc(c.region)}</span>` : ""}
          ${c.locale ? `<span class="chip">${esc(c.locale)}</span>` : ""}${c.hbcu ? `<span class="chip">HBCU</span>` : ""}
        </div>
      </div>
      <div class="scorecard">
        <div><span class="k">Actual first-year retention</span><span class="v num">${pct(c.retention)}</span><span class="k">students who started Fall 2023</span></div>
        <div><span class="k">Predicted retention</span><span class="v num" style="color:var(--accent)">${pct(c.pred_retention)}</span>
          <span class="k">${err == null ? "" : `off by ${Math.abs(err * 100).toFixed(1)} pts (${err > 0 ? "too high" : "too low"})`}</span></div>
        <div><span class="k">Chance of being in the bottom quarter</span><span class="v num" style="color:var(--risk)">${pct(c.p_at_risk, 0)}</span><span class="k">calibrated probability</span></div>
      </div>
      <article class="panel">
        <div class="panel-head"><div><p class="eyebrow">Where it sits</p><h3>Actual and predicted retention</h3></div><div class="chips">${statusPill}${truth}</div></div>
        ${retbar(c.retention, c.pred_retention)}
        <p class="note">${esc(sourceNote)}</p>
      </article>
      <article class="panel">
        <div class="panel-head"><div><p class="eyebrow">Explanation</p><h3>What moves this prediction</h3></div></div>
        <p class="note">Each bar shows how the final model's prediction changes if this one input is replaced by the value of a typical training college, holding everything else fixed.</p>
        ${driversHTML(d.drivers)}
      </article>
      <article class="panel">
        <div class="panel-head"><div><p class="eyebrow">Reported data</p><h3>All 25 inputs</h3></div></div>
        <dl class="facts">${facts}</dl>
      </article>
    </div>
    <aside class="sidecol">
      <article class="panel">
        <p class="eyebrow">Risk flag</p>
        <div class="big-num num" style="color:var(--risk)">${pct(c.p_at_risk, 0)}</div>
        ${gauge(c.p_at_risk)}
        <p class="note">${flag ? "Above" : "Below"} the flag line. Change how cautious the flag is on the <a href="#watchlist">Watchlist</a>.</p>
        <button class="btn primary" type="button" id="toWhatIf">Open in the what-if simulator</button>
      </article>
      <article class="panel">
        <p class="eyebrow">Similar colleges</p>
        <p class="note">Nearest by admissions, cost, student mix and type (race/ethnicity not used).</p>
        <ul class="similar">${d.similar.map(s => `<li data-id="${s.id}"><span><b>${esc(s.name)}</b><br><small>${esc(s.city)}, ${esc(s.state)} · ${esc(CONTROL[s.control])}</small></span>
          <span class="num" style="text-align:right">${pct(s.retention, 0)}<br><small>${pct(s.p_at_risk, 0)} risk</small></span></li>`).join("")}</ul>
      </article>
    </aside></div>`;
  $("#toWhatIf").addEventListener("click", () => { startWhatIf({ id, name: c.name, features: d.features }); location.hash = "whatif"; });
  $$(".similar li", el).forEach(li => li.addEventListener("click", () => location.hash = "college-" + li.dataset.id));
}

/* ------------------------------------------------------------ what-if */
function sliderSpec(f) {
  const m = S.fmeta[f];
  let lo = m.p01, hi = m.p99;
  if (m.kind === "share") { lo = Math.max(0, Math.floor(lo * 100) / 100); hi = Math.min(1, Math.ceil(hi * 100) / 100); return { lo, hi, step: 0.005 }; }
  if (m.kind === "sat") return { lo: Math.floor(lo / 10) * 10, hi: Math.ceil(hi / 10) * 10, step: 5 };
  if (m.kind === "count") return { lo: Math.log10(Math.max(50, lo)), hi: Math.log10(hi), step: 0.01, log: true };
  const raw = (hi - lo) / 200, mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const step = Math.ceil(raw / mag) * mag;
  return { lo: Math.floor(lo / step) * step, hi: Math.ceil(hi / step) * step, step };
}

function buildForm() {
  const form = $("#wiForm");
  form.innerHTML = Object.keys(GROUPS).map(g => `
    <details class="wi-group" ${g === "demographics" ? "" : "open"}>
      <summary><span>${GROUPS[g]}<small>${g === "demographics" ? "removed in experiment E2; changes here move predictions only slightly" : S.meta.groups[g].length + " inputs"}</small></span></summary>
      <div class="wi-fields">${S.meta.groups[g].map(fieldHTML).join("")}</div>
    </details>`).join("");
  form.addEventListener("input", onFieldInput);
  form.addEventListener("change", onFieldInput);
}

function fieldHTML(f) {
  const m = S.fmeta[f], id = "wi-" + f;
  if (m.kind === "category") {
    return `<div class="field" data-f="${f}"><div class="field-top"><label for="${id}">${esc(m.label)}</label></div>
      <select id="${id}" data-f="${f}">${Object.entries(m.options).map(([k, v]) => `<option value="${k}">${esc(v)}</option>`).join("")}</select></div>`;
  }
  if (m.kind === "flag") {
    return `<div class="field" data-f="${f}"><div class="field-top"><label for="${id}">${esc(m.label)}</label></div>
      <label class="toggle"><input type="checkbox" id="${id}" data-f="${f}"> Yes</label></div>`;
  }
  const sp = sliderSpec(f);
  const missable = m.missing_share > 0.05;
  return `<div class="field" data-f="${f}">
    <div class="field-top"><label for="${id}" title="${esc(m.help)}">${esc(m.label)}</label><output id="${id}-out"></output></div>
    <input type="range" id="${id}" data-f="${f}" min="${sp.lo}" max="${sp.hi}" step="${sp.step}">
    ${missable ? `<label class="miss"><input type="checkbox" id="${id}-na" data-na="${f}"> Not reported (${pct(m.missing_share, 0)} of colleges)</label>` : ""}
    ${m.help ? `<span class="hint">${esc(m.help)}</span>` : ""}</div>`;
}

function setField(f, v) {
  const m = S.fmeta[f], el = $("#wi-" + f);
  if (m.kind === "category") { if (v != null) el.value = String(Math.round(v)); }
  else if (m.kind === "flag") el.checked = v >= 1;
  else {
    const sp = sliderSpec(f), na = $("#wi-" + f + "-na");
    if (v == null) { if (na) { na.checked = true; el.disabled = true; } el.value = sp.log ? Math.log10(m.median) : m.median; }
    else {
      if (na) { na.checked = false; el.disabled = false; }
      const sv = sp.log ? Math.log10(Math.max(1, v)) : v;
      if (sv < sp.lo) el.min = sv; if (sv > sp.hi) el.max = sv;
      el.value = sv;
    }
    $("#wi-" + f + "-out").textContent = fmtFeature(f, v);
  }
}

function readField(f) {
  const m = S.fmeta[f], el = $("#wi-" + f);
  if (m.kind === "category") return +el.value;
  if (m.kind === "flag") return el.checked ? 1 : 0;
  const na = $("#wi-" + f + "-na");
  if (na && na.checked) return null;
  const v = +el.value;
  return sliderSpec(f).log ? Math.round(Math.pow(10, v)) : v;
}

let predT;
function onFieldInput(e) {
  const f = e.target.dataset.f || e.target.dataset.na;
  if (!f) return;
  if (e.target.dataset.na) $("#wi-" + f).disabled = e.target.checked;
  const v = readField(f);
  S.wi.values[f] = v;
  const out = $("#wi-" + f + "-out");
  if (out) out.textContent = fmtFeature(f, v);
  const base = S.wi.base[f];
  const changed = !(v === base || (v != null && base != null && Math.abs(v - base) <= Math.abs(base) * 0.004 + 1e-9));
  $(`.field[data-f="${f}"]`).classList.toggle("changed", changed);
  clearTimeout(predT); predT = setTimeout(runPredict, 120);
}

function startWhatIf(src) {
  const baseline = Object.fromEntries(S.meta.features.map(m => [m.name, m.median]));
  if (src) { S.wi.base = { ...src.features }; S.wi.label = src.name; S.wi.loadedId = src.id; }
  else { S.wi.base = baseline; S.wi.label = "a typical training college"; S.wi.loadedId = null; }
  S.wi.values = { ...S.wi.base };
  S.wi.start = null; S.wi.last = null; S.wi.gen = (S.wi.gen || 0) + 1;
  Object.keys(S.wi.values).forEach(f => setField(f, S.wi.values[f]));
  $$(".field.changed").forEach(x => x.classList.remove("changed"));
  $("#wiStart").innerHTML = src ? `Starting from <b>${esc(src.name)}</b>. Move any input to see how the prediction responds.`
    : `Starting from a typical training college (median of every input). Load a real college from <a href="#lookup">College lookup</a>.`;
  $("#wiReset").disabled = !src;
  runPredict(true);
}

async function runPredict(isStart = false) {
  isStart = isStart === true;
  const seq = S.wi.seq = (S.wi.seq || 0) + 1, startGen = S.wi.gen;
  let r;
  try { r = await api("/api/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ features: S.wi.values }) }); }
  catch (e) { $("#wiResult").innerHTML = `<p>Prediction failed: ${esc(e.message)}</p>`; return; }
  if (startGen !== S.wi.gen) return;                    // a newer starting point was loaded
  if (isStart) S.wi.start = r;
  if (seq !== S.wi.seq) {                               // a newer request is in flight or done
    if (isStart && S.wi.last) renderWi(S.wi.last);      // refresh its deltas against the real start
    return;
  }
  S.wi.last = r;
  if (!S.wi.start) return;                              // wait for the starting prediction
  renderWi(r);
}

function renderWi(r) {
  const d = r.pred_retention - S.wi.start.pred_retention, dp = r.p_at_risk - S.wi.start.p_at_risk;
  const flag = r.p_at_risk > thr();
  $("#wiResult").innerHTML = `
    <div><p class="eyebrow">Predicted first-year retention</p>
      <div class="big-num num">${(r.pred_retention * 100).toFixed(1)}<small>%</small></div>
      <span class="delta ${d > 0.0005 ? "up" : d < -0.0005 ? "down" : ""}">${Math.abs(d) < 0.0005 ? "No change from the starting point" : signedPts(d) + " pts vs. " + esc(S.wi.label)}</span></div>
    ${retbar(null, r.pred_retention)}
    <div><div class="panel-head" style="margin-bottom:8px"><p class="eyebrow">Chance of being in the bottom quarter</p>${flag ? `<span class="pill risk">Flagged</span>` : `<span class="pill ok">Not flagged</span>`}</div>
      <div class="big-num num" style="font-size:2.2rem;color:var(--risk)">${pct(r.p_at_risk, 0)}</div>
      <span class="delta ${dp < -0.005 ? "up" : dp > 0.005 ? "down" : ""}">${Math.abs(dp) < 0.005 ? "" : (dp > 0 ? "+" : "−") + Math.abs(dp * 100).toFixed(0) + " pts of risk"}</span>
      ${gauge(r.p_at_risk)}</div>
    <div><p class="eyebrow" style="margin-bottom:8px">Biggest influences vs. a typical college</p>${driversHTML(r.drivers, 7)}</div>`;
}

function initWhatIf() {
  buildForm();
  $("#wiTypical").addEventListener("click", () => startWhatIf(null));
  $("#wiReset").addEventListener("click", () => {
    if (S.wi.loadedId) startWhatIf({ id: S.wi.loadedId, name: S.wi.label, features: S.wi.base });
  });
}

/* ------------------------------------------------------------ watchlist */
function confusion(t) {
  const { p, y } = S.results.decision_lab;
  let tp = 0, fp = 0, fn = 0, tn = 0;
  for (let i = 0; i < p.length; i++) { const f = p[i] > t; if (f && y[i]) tp++; else if (f) fp++; else if (y[i]) fn++; else tn++; }
  return { tp, fp, fn, tn, n: p.length, cost: (fp + S.ratio * fn) / p.length };
}

function renderDecision() {
  const t = thr(), c = confusion(t);
  $("#ratioOut").textContent = S.ratio + "×";
  $("#ratioExplain").innerHTML = `Missing an at-risk college counts as <b>${S.ratio}</b> false alarm${S.ratio === 1 ? "" : "s"}, so a college is flagged when its chance of being at risk is above <b>${pct(t, 0)}</b> (Bayes rule: 1 / (1 + ${S.ratio})).`;
  $("#confusion").innerHTML = `
    <div class="cm-tp"><span class="v num">${c.tp}</span><span class="k">At-risk colleges caught</span></div>
    <div class="cm-fn"><span class="v num">${c.fn}</span><span class="k">At-risk colleges missed</span></div>
    <div class="cm-fp"><span class="v num">${c.fp}</span><span class="k">False alarms</span></div>
    <div class="cm-tn"><span class="v num">${c.tn}</span><span class="k">Correctly not flagged</span></div>
    <p class="note" style="grid-column:1/-1">On ${c.n.toLocaleString()} training colleges, cross-validated. Recall ${pct(c.tp / (c.tp + c.fn), 0)}, precision ${pct(c.tp / Math.max(1, c.tp + c.fp), 0)}.</p>`;
  const xs = [], ys = [];
  for (let k = 2; k <= 90; k += 2) { const tt = k / 100; xs.push(tt); ys.push(confusion(tt).cost); }
  draw("cost", () => Charts.line($("#costChart"), [{ x: xs, y: ys, color: "var(--risk)", area: true, label: "Expected cost" }],
    { height: 190, xfmt: v => Math.round(v * 100) + "%", yfmt: v => v.toFixed(2), xlabel: "Flag threshold (chance of being at risk)",
      marker: { x: t, y: c.cost, label: `cost ${c.cost.toFixed(3)} per college` }, ymin: 0 }));
}

function wlRows() {
  const w = S.wl, q = w.q.toLowerCase().trim();
  let rows = S.colleges.filter(c => c.source !== "outside cohort");
  if (q) rows = rows.filter(c => c._hay.includes(q));
  if (w.state) rows = rows.filter(c => c.state === w.state);
  if (w.control) rows = rows.filter(c => String(c.control) === w.control);
  if (w.flagged) rows = rows.filter(c => c.p_at_risk > thr());
  const k = w.sort, dir = w.asc ? 1 : -1;
  return rows.sort((a, b) => ((a[k] ?? -1) > (b[k] ?? -1) ? 1 : (a[k] ?? -1) < (b[k] ?? -1) ? -1 : 0) * dir || a.name.localeCompare(b.name));
}

function renderWatchlist() {
  const rows = wlRows(), per = 25, pages = Math.max(1, Math.ceil(rows.length / per));
  S.wl.page = Math.min(S.wl.page, pages - 1);
  const slice = rows.slice(S.wl.page * per, S.wl.page * per + per);
  const cols = [["name", "College"], ["state", "State"], ["control", "Type"], ["undergrads", "Undergrads", "n"],
                ["pred_retention", "Predicted", "n"], ["p_at_risk", "Chance at risk"], ["retention", "Actual", "n"], ["at_risk", "Outcome"], [null, "Flag"]];
  $("#wlTable").innerHTML = `<thead><tr>${cols.map(([k, l, cls]) => `<th ${k ? `data-sort="${k}"` : ""} class="${cls || ""} ${S.wl.sort === k ? "sorted" + (S.wl.asc ? " asc" : "") : ""}" scope="col">${l}</th>`).join("")}</tr></thead>
    <tbody>${slice.map(c => `<tr data-id="${c.id}">
      <td><b>${esc(c.name)}</b><br><small style="color:var(--muted)">${esc(c.city)}${c.source === "test set" ? " · test set" : ""}</small></td>
      <td>${esc(c.state)}</td><td>${esc(CONTROL[c.control])}</td><td class="n">${int(c.undergrads)}</td>
      <td class="n">${pct(c.pred_retention)}</td>
      <td><div class="pbar"><i><b style="width:${(c.p_at_risk * 100).toFixed(1)}%"></b></i><span>${pct(c.p_at_risk, 0)}</span></div></td>
      <td class="n">${pct(c.retention)}</td>
      <td>${c.at_risk ? `<span class="pill warn">Bottom quarter</span>` : `<span class="pill neutral">Above</span>`}</td>
      <td>${c.p_at_risk > thr() ? `<span class="pill risk">Flagged</span>` : `<span class="pill ok">Clear</span>`}</td></tr>`).join("") ||
      `<tr><td colspan="9" style="text-align:center;color:var(--muted);padding:30px">No colleges match these filters.</td></tr>`}</tbody>`;
  const caught = rows.filter(c => c.p_at_risk > thr() && c.at_risk).length;
  $("#wlPager").innerHTML = `<span>${rows.length.toLocaleString()} colleges${S.wl.flagged ? ` flagged; ${caught} of them are actually in the bottom quarter` : ""}</span>
    <span class="btn-row"><button class="btn sm" type="button" data-pg="-1" ${S.wl.page ? "" : "disabled"}>Previous</button>
    <span style="align-self:center">Page ${S.wl.page + 1} of ${pages}</span>
    <button class="btn sm" type="button" data-pg="1" ${S.wl.page < pages - 1 ? "" : "disabled"}>Next</button></span>`;
}

function initWatchlist() {
  const sel = $("#wlState");
  S.meta.states.forEach(s => sel.insertAdjacentHTML("beforeend", `<option>${esc(s)}</option>`));
  $("#cutoffTxt").textContent = pct(S.meta.config.at_risk_cutoff);
  const r = $("#ratio"); r.value = S.ratio;
  r.addEventListener("input", () => { S.ratio = +r.value; store.set("rr-ratio", S.ratio); S.wl.page = 0; renderDecision(); renderWatchlist(); renderOverview(); });
  $("#wlSearch").addEventListener("input", e => { S.wl.q = e.target.value; S.wl.page = 0; renderWatchlist(); });
  sel.addEventListener("change", e => { S.wl.state = e.target.value; S.wl.page = 0; renderWatchlist(); });
  $("#wlControl").addEventListener("change", e => { S.wl.control = e.target.value; S.wl.page = 0; renderWatchlist(); });
  $("#wlFlagged").addEventListener("change", e => { S.wl.flagged = e.target.checked; S.wl.page = 0; renderWatchlist(); });
  $("#wlTable").addEventListener("click", e => {
    const th = e.target.closest("th[data-sort]");
    if (th) { const k = th.dataset.sort; S.wl.asc = S.wl.sort === k ? !S.wl.asc : ["name", "state"].includes(k); S.wl.sort = k; renderWatchlist(); return; }
    const tr = e.target.closest("tr[data-id]"); if (tr) location.hash = "college-" + tr.dataset.id;
  });
  $("#wlPager").addEventListener("click", e => { const b = e.target.closest("[data-pg]"); if (b) { S.wl.page += +b.dataset.pg; renderWatchlist(); } });
  $("#wlDownload").addEventListener("click", () => {
    const rows = wlRows(), head = ["unitid", "name", "city", "state", "type", "undergraduates", "predicted_retention", "p_at_risk", "flagged", "actual_retention", "actually_bottom_quarter", "prediction_source"];
    const q = v => `"${String(v ?? "").replace(/"/g, '""')}"`;
    const csv = [head.join(",")].concat(rows.map(c => [c.id, q(c.name), q(c.city), c.state, q(CONTROL[c.control]), c.undergrads ?? "",
      c.pred_retention?.toFixed(4), c.p_at_risk?.toFixed(4), c.p_at_risk > thr() ? 1 : 0, c.retention ?? "", c.at_risk, q(c.source)].join(","))).join("\n");
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
    a.download = `retention_watchlist_ratio${S.ratio}.csv`; a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  });
  renderDecision(); renderWatchlist();
}

/* ------------------------------------------------------------ evidence */
function seg(id, options, value) {
  return `<div class="seg" id="${id}" role="group">${options.map(([v, l]) => `<button type="button" data-v="${v}" aria-pressed="${v === value}">${l}</button>`).join("")}</div>`;
}
function onSeg(id, fn) {
  $("#" + id).addEventListener("click", e => {
    const b = e.target.closest("button"); if (!b) return;
    $$("#" + id + " button").forEach(x => x.setAttribute("aria-pressed", x === b)); fn(b.dataset.v);
  });
}

function testVerdict(t, cvReg, cvClf) {
  const inside = (k, v) => v >= t[k]["ci low"] && v <= t[k]["ci high"];
  const ok = inside("MAE", cvReg["MAE mean"]) && inside("ROC-AUC", cvClf["ROC-AUC mean"]) && inside("R2", cvReg["R2 mean"]);
  return ok ? "Every cross-validation estimate falls inside the test-set 95% interval, so the scores held up on colleges the model never saw. Test scores are a little lower than the CV estimates, as is usual for one 348-college sample."
            : "Some cross-validation estimates fall outside the test-set 95% interval, so treat the CV numbers as optimistic.";
}

function renderEvidence() {
  const R = S.results, chosen = R.chosen;
  const t = Object.fromEntries(R.test_final.map(r => [r.metric, r]));
  const mc = R.model_comparison;
  const reg = mc.filter(r => r.task === "regression"), clf = mc.filter(r => r.task === "classification");
  const cvReg = reg.find(r => r.model === chosen.regression), cvClf = clf.find(r => r.model === chosen.classification);
  const tile = (k, label, fmt, hint) => `<div><span class="k">${label}</span><span class="v num">${fmt(t[k].value)}</span>
    <span class="ci">95% CI ${fmt(t[k]["ci low"])} – ${fmt(t[k]["ci high"])}</span>${hint ? `<span class="k">${hint}</span>` : ""}</div>`;
  const cfg = S.meta.config;

  $("#evidence").innerHTML = `
  <article class="panel" id="ev-test">
    <div class="panel-head"><div><p class="eyebrow">Final check · 348 held-out colleges · scored once</p><h2>Test-set results</h2></div>
      <span class="chip">${esc(cfg.regressor)} for retention · calibrated ${esc(cfg.classifier)} for risk</span></div>
    <div class="testcard">
      ${tile("MAE", "Mean absolute error", v => pts(v), `CV estimate ${pts(cvReg["MAE mean"])}`)}
      ${tile("R2", "R² (retention rate)", f2, `CV estimate ${f2(cvReg["R2 mean"])}`)}
      ${tile("ROC-AUC", "ROC-AUC (at-risk flag)", f3, `CV estimate ${f3(cvClf["ROC-AUC mean"])}`)}
      ${tile("Avg precision", "Average precision", f3, "prior rate 0.25")}
      ${tile("Recall", "Recall at the flag line", v => pct(v, 0), `threshold ${pct(cfg.threshold, 0)} (${cfg.cost_ratio}× ratio)`)}
      ${tile("Precision", "Precision at the flag line", v => pct(v, 0))}
      ${tile("Flagged share", "Share of colleges flagged", v => pct(v, 0))}
      ${tile("Brier", "Brier score", f3, "lower is better; 0.19 for always 25%")}
    </div>
    <p class="finding">${testVerdict(t, cvReg, cvClf)}
      The typical prediction is off by about <b>${pts(t.MAE.value)}</b> of retention, and a random at-risk college is ranked above a random safe one <b>${pct(t["ROC-AUC"].value, 0)}</b> of the time.
      R² is lower than cross-validation suggested because a few test colleges with very unusual retention dominate the squared error (RMSE ${pts(t.RMSE.value)}).</p>
  </article>

  <article class="panel" id="ev-m1">
    <div class="panel-head"><div><p class="eyebrow">M1 · nested cross-validation, 5 × 3 outer folds</p><h2>Model comparison</h2></div>
      ${seg("m1Task", [["regression", "Retention rate"], ["classification", "At-risk flag"]], "regression")}</div>
    <div id="m1Chart" class="chart"></div>
    <div class="scroll-x" id="m1Table"></div>
  </article>

  <article class="panel" id="ev-e1">
    <div class="panel-head"><div><p class="eyebrow">E1 · research question 1</p><h2>Which feature groups carry the signal?</h2></div>
      <div class="btn-row">${seg("e1Task", [["regression", "Retention (R²)"], ["classification", "At-risk (AUC)"]], "regression")}
      ${seg("e1Kind", [["tree", "Tree model"], ["linear", "Linear model"]], "tree")}</div></div>
    <div class="grid-2"><div><h3>Score lost when the group is removed</h3><div id="e1Drop" class="chart"></div></div>
      <div><h3>Score with only that group</h3><div id="e1Only" class="chart"></div></div></div>
    <p class="finding" id="e1Finding"></p>
  </article>

  <article class="panel" id="ev-e2">
    <div class="panel-head"><div><p class="eyebrow">E2 · research question 3</p><h2>Without race/ethnicity and share-women features</h2></div>
      ${seg("e2Group", [["Control", "By control"], ["Size", "By size"], ["HBCU", "HBCU"], ["Region", "By region"]], "Control")}</div>
    <div class="scroll-x" id="e2Summary"></div>
    <div class="legend"><span><i style="background:var(--accent)"></i>All 25 features</span><span><i style="background:var(--blue)"></i>Without sensitive features</span></div>
    <div id="e2Chart" class="chart"></div>
    <p class="finding" id="e2Finding"></p>
  </article>

  <article class="panel" id="ev-e3">
    <div class="panel-head"><div><p class="eyebrow">E3 · research question 2</p><h2>Cost-sensitive decisions</h2></div></div>
    <div class="grid-2">
      <div><h3>Are the probabilities honest?</h3><div id="e3Rel" class="chart"></div>
        <div class="legend"><span><i style="background:var(--accent)"></i>Calibrated (isotonic)</span><span><i style="background:var(--faint)"></i>Uncalibrated</span><span>dashed: perfect calibration</span></div></div>
      <div><h3>Expected cost per college</h3><div class="scroll-x" id="e3Table"></div></div>
    </div>
    <p class="finding" id="e3Finding"></p>
  </article>

  <article class="panel" id="ev-e4">
    <div class="panel-head"><div><p class="eyebrow">E4</p><h2>Robustness checks</h2></div></div>
    <div class="scroll-x" id="e4Table"></div>
    <p class="finding" id="e4Finding"></p>
  </article>

  <article class="panel" id="ev-e5">
    <div class="panel-head"><div><p class="eyebrow">E5</p><h2>Error analysis</h2></div>
      ${seg("e5Task", [["regression", "Retention"], ["classification", "At-risk"]], "regression")}</div>
    <div class="grid-2">
      <div><h3>Permutation importance</h3><div id="e5Imp" class="chart"></div>
        <div class="legend">${Object.entries(GROUPS).map(([g, l]) => `<span><i style="background:${GROUP_COLORS[g]}"></i>${l}</span>`).join("")}</div></div>
      <div><div class="panel-head"><h3>Partial dependence</h3><select id="pdSel" aria-label="Feature for partial dependence">${Object.keys(R.partial_dependence).map(f => `<option value="${f}">${esc(S.fmeta[f].label)}</option>`).join("")}</select></div>
        <div id="e5Pd" class="chart"></div><p class="note">Average predicted retention as one input changes, all others kept as reported.</p></div>
    </div>
    <h3>The 20 largest cross-validated errors</h3>
    <div class="scroll-x" id="e5Errors"></div>
  </article>`;

  /* M1 */
  const baseReg = R.baselines.filter(r => r.task === "regression"), baseClf = R.baselines.filter(r => r.task === "classification");
  const m1 = task => {
    const isReg = task === "regression", rows = isReg ? reg : clf, key = isReg ? "MAE" : "ROC-AUC";
    const dummy = (isReg ? baseReg : baseClf)[0];
    const items = rows.map(r => ({ label: r.model, value: r[key + " mean"], err: r[key + " std"],
      color: r.model === chosen[task] ? "var(--accent)" : "var(--faint)" }));
    draw("m1", () => Charts.barsH($("#m1Chart"), items, isReg
      ? { fmt: v => (v * 100).toFixed(2) + " pts", tick: v => (v * 100).toFixed(1), min: 0.05, ref: dummy ? null : null, labelW: 160 }
      : { fmt: v => v.toFixed(3), tick: v => v.toFixed(2), min: 0.85, labelW: 160 }));
    const cols = isReg ? [["MAE", v => pts(v, 2)], ["RMSE", v => pts(v, 2)], ["R2", f3]] : [["ROC-AUC", f3], ["Avg precision", f3], ["F1", f3], ["Recall", f3]];
    const all = [...(isReg ? baseReg : baseClf).map(r => ({ ...r, model: r.model + " · baseline" })), ...rows];
    $("#m1Table").innerHTML = `<table class="mini"><thead><tr><th>Model</th>${cols.map(c => `<th class="n">${c[0]}</th>`).join("")}<th>Tuned hyperparameters</th></tr></thead>
      <tbody>${all.map(r => `<tr class="${r.model === chosen[task] ? "best" : ""}"><td>${esc(r.model)}${r.model === chosen[task] ? " ✓" : ""}</td>
      ${cols.map(([k, f]) => `<td class="n">${f(r[k + " mean"])} <small style="color:var(--muted)">± ${f(r[k + " std"])}</small></td>`).join("")}
      <td class="mono" style="font-size:.72rem;color:var(--muted)">${esc((r["best params"] || "").replace(/model__/g, "").replace(/[{}"]/g, "").replace(/\d+\.\d{4,}(e-?\d+)?/g, m => String(+(+m).toPrecision(3))))}</td></tr>`).join("")}</tbody></table>
      <p class="note">${isReg ? `Chosen by lowest MAE. The mean-only baseline has an MAE of ${pts(dummy["MAE mean"], 1)}.` : "Chosen by highest ROC-AUC. A dummy classifier scores 0.50."} Error bars show ± one standard deviation across the 15 outer folds.</p>`;
  };
  m1("regression"); onSeg("m1Task", m1);

  /* E1 */
  let e1t = "regression", e1k = "tree";
  const e1 = () => {
    const rows = R.e1_ablation.filter(r => r.task === e1t && r.kind === e1k);
    const key = e1t === "regression" ? "R2" : "ROC-AUC", all = rows.find(r => r.variant === "All features");
    const drop = rows.filter(r => r.variant === "Without group").map(r => ({ label: GROUPS[r.group], value: -r["delta vs all"], err: r[key + " std"] / Math.sqrt(15), color: GROUP_COLORS[r.group] }))
      .sort((a, b) => b.value - a.value);
    const only = rows.filter(r => r.variant === "Only group").map(r => ({ label: GROUPS[r.group], value: r[key + " mean"], color: GROUP_COLORS[r.group] }))
      .sort((a, b) => b.value - a.value);
    draw("e1a", () => Charts.barsH($("#e1Drop"), drop, { fmt: v => (v >= 0 ? "−" : "+") + Math.abs(v).toFixed(3), tick: v => v.toFixed(2), labelW: 130 }));
    draw("e1b", () => Charts.barsH($("#e1Only"), only, { fmt: f3, tick: v => v.toFixed(1), ref: all[key + " mean"], min: e1t === "regression" ? 0 : 0.5, labelW: 130 }));
    const top = drop[0], best = only[0];
    $("#e1Finding").innerHTML = `With all features, ${esc(all.model)} reaches ${key} ${f3(all[key + " mean"])} (dashed line). <b>${esc(best.label)}</b> alone gets the closest (${f3(best.value)}), while removing <b>${esc(top.label)}</b> costs the most (${f3(top.value)}). ${top.value < 0.05 ? "Even that loss is small: the groups overlap, so the others carry much of the same information." : "That group carries information the others cannot replace."}`;
  };
  e1(); onSeg("e1Task", v => { e1t = v; e1(); }); onSeg("e1Kind", v => { e1k = v; e1(); });

  /* E2 */
  const s2 = R.e2_sensitive;
  $("#e2Summary").innerHTML = `<table class="mini"><thead><tr><th>Features</th><th class="n">Inputs</th><th class="n">MAE</th><th class="n">R²</th><th class="n">ROC-AUC</th><th class="n">Avg precision</th></tr></thead>
    <tbody>${s2.map(r => `<tr><td>${esc(r.features)}</td><td class="n">${r.n_features}</td><td class="n">${pts(r.MAE, 2)}</td><td class="n">${f3(r.R2)}</td><td class="n">${f3(r["ROC-AUC"])}</td><td class="n">${f3(r["Avg precision"])}</td></tr>`).join("")}</tbody></table>`;
  const e2 = g => {
    const a = R.e2_groups.filter(r => r.grouping === g && r.features === "all");
    const b = R.e2_groups.filter(r => r.grouping === g && r.features === "no_sensitive");
    const rows = a.map(r => ({ label: `${r.group} (${r.n})`, a: r.MAE, b: (b.find(x => x.group === r.group) || {}).MAE }));
    draw("e2", () => Charts.pairedH($("#e2Chart"), rows, { names: ["All features", "Without sensitive"], fmt: v => pts(v, 1), tick: v => (v * 100).toFixed(0), labelW: 190 }));
  };
  e2("Control"); onSeg("e2Group", e2);
  const dMae = s2[1].MAE - s2[0].MAE, dAuc = s2[1]["ROC-AUC"] - s2[0]["ROC-AUC"];
  const ctrl = R.e2_groups.filter(r => r.grouping === "Control" && r.features === "all");
  const worst = ctrl.slice().sort((x, y) => y.MAE - x.MAE)[0];
  const small = Math.abs(dMae) < 0.001 && Math.abs(dAuc) < 0.005;
  $("#e2Finding").innerHTML = `Removing the 7 demographic inputs changes MAE by <b>${signedPts(dMae, 2)} pts</b> and ROC-AUC by <b>${dAuc >= 0 ? "+" : "−"}${Math.abs(dAuc).toFixed(3)}</b>. ${small
    ? "The model barely needs them: admissions, cost and student mix already carry that information."
    : "That is a real but modest loss: the demographic shares carry some information the other inputs do not. Leaving them out costs a little accuracy in exchange for a model that does not use race or sex."}
    The gap between institution types is much larger than the gap between feature sets: ${esc(worst.group)} colleges have the largest error (${pts(worst.MAE)}) either way.`;

  /* E3 */
  const rel = R.e3_reliability.filter(r => r.bin >= 0), relSum = R.e3_reliability.filter(r => r.bin < 0);
  const series = ["calibrated", "uncalibrated"].filter(m => rel.some(r => r.model === m)).map(m => {
    const rr = rel.filter(r => r.model === m);
    return { x: rr.map(r => r["mean predicted"]), y: rr.map(r => r["observed share"]), color: m === "calibrated" ? "var(--accent)" : "var(--faint)", points: true, label: m, width: m === "calibrated" ? 2.4 : 1.6 };
  });
  draw("e3", () => Charts.line($("#e3Rel"), series, { height: 260, xmin: 0, xmax: 1, ymin: 0, ymax: 1, diag: true, xfmt: v => pct(v, 0), yfmt: v => pct(v, 0), xlabel: "Predicted chance of being at risk → observed share" }));
  const costs = R.e3_costs;
  const ratios = [...new Set(costs.map(r => r["cost ratio"]))];
  const get = (ratio, rule) => costs.find(r => r["cost ratio"] === ratio && r.rule === rule);
  $("#e3Table").innerHTML = `<table class="mini"><thead><tr><th class="n">Ratio</th><th class="n">Bayes threshold</th><th class="n">Bayes cost</th><th class="n">0.5 cost</th><th class="n">Flag nobody</th><th class="n">Recall (Bayes)</th></tr></thead>
    <tbody>${ratios.map(q => { const b = get(q, "Bayes threshold"), d = get(q, "Default 0.5"), n = get(q, "Flag nobody");
      return `<tr class="${q === cfg.cost_ratio ? "best" : ""}"><td class="n">${q}×</td><td class="n">${pct(b.threshold, 0)}</td><td class="n"><b>${f3(b["expected cost"])}</b></td><td class="n">${f3(d["expected cost"])}</td><td class="n">${f3(n["expected cost"])}</td><td class="n">${pct(b.recall, 0)}</td></tr>`; }).join("")}</tbody></table>
    <p class="note">Cost per college with a false alarm = 1 and a missed at-risk college = ratio. The highlighted row is the ratio the live flag uses by default.</p>`;
  const b10 = get(10, "Bayes threshold"), d10 = get(10, "Default 0.5");
  const cal = relSum.find(r => r.model === "calibrated"), unc = relSum.find(r => r.model === "uncalibrated");
  $("#e3Finding").innerHTML = `When a missed at-risk college costs 10 false alarms, the Bayes threshold cuts expected cost from ${f3(d10["expected cost"])} to <b>${f3(b10["expected cost"])}</b> per college (${pct(1 - b10["expected cost"] / d10["expected cost"], 0)} lower) by catching ${pct(b10.recall, 0)} of at-risk colleges instead of ${pct(d10.recall, 0)}. The gain grows with the ratio; at 1× the two rules match. ${cal && unc ? `Calibration brings the Brier score from ${f3(unc.brier)} to ${f3(cal.brier)}.` : ""}`;

  /* E4 */
  const e4 = R.e4_robustness;
  $("#e4Table").innerHTML = `<table class="mini"><thead><tr><th>Check</th><th>Variant</th><th class="n">Colleges</th><th class="n">MAE</th><th class="n">ROC-AUC</th></tr></thead>
    <tbody>${e4.map(r => `<tr><td>${esc(r.check)}</td><td>${esc(r.variant)}</td><td class="n">${int(r.n)}</td><td class="n">${pts(r.MAE, 2)}${r["MAE std"] != null ? ` <small style="color:var(--muted)">± ${pts(r["MAE std"], 2)}</small>` : ""}</td><td class="n">${f3(r["ROC-AUC"])}</td></tr>`).join("")}</tbody></table>`;
  const sz = e4.filter(r => r.check.startsWith("College size")), seeds = e4.filter(r => r.check === "Random seed");
  const ref = e4.find(r => r.variant.startsWith("Main")), ext = e4.find(r => r.variant.startsWith("Train with"));
  const seedSpread = Math.max(...seeds.map(r => r.MAE)) - Math.min(...seeds.map(r => r.MAE));
  $("#e4Finding").innerHTML = `Changing the random seed moves MAE by at most ${pts(seedSpread, 2)}. Adding the 68 colleges with 0% or 100% retention to training ${ext.MAE > ref.MAE ? "worsens" : "changes"} MAE on regular colleges from ${pts(ref.MAE, 2)} to ${pts(ext.MAE, 2)}, so leaving them out was right. Small colleges are hardest: MAE is <b>${pts(sz[0].MAE)}</b> for ≤ 500 undergraduates against ${pts(sz[sz.length - 1].MAE)} for the largest, as expected when a few students move the rate.`;

  /* E5 */
  const e5 = task => {
    const rows = R.e5_importance.filter(r => r.task === task).slice(0, 12);
    draw("e5", () => Charts.barsH($("#e5Imp"), rows.map(r => ({ label: S.fmeta[r.feature].label, value: r.importance, err: r.std, color: GROUP_COLORS[r.group] })),
      task === "regression" ? { fmt: v => "+" + (v * 100).toFixed(2), tick: v => (v * 100).toFixed(1), labelW: 200 } : { fmt: v => "−" + v.toFixed(3), tick: v => v.toFixed(2), labelW: 200 }));
  };
  e5("regression"); onSeg("e5Task", e5);
  const pd = f => {
    const c = R.partial_dependence[f], kind = S.fmeta[f].kind;
    draw("pd", () => Charts.line($("#e5Pd"), [{ x: c.x, y: c.y, color: "var(--accent)", area: true }],
      { height: 230, xfmt: v => kind === "share" ? pct(v, 0) : kind === "money" ? "$" + (v / 1000).toFixed(0) + "k" : int(v), yfmt: v => pct(v, 0), xlabel: S.fmeta[f].label }));
  };
  pd(Object.keys(R.partial_dependence)[0]);
  $("#pdSel").addEventListener("change", e => pd(e.target.value));
  $("#e5Errors").innerHTML = `<table class="mini"><thead><tr><th>College</th><th>State</th><th>Type</th><th class="n">Undergrads</th><th class="n">Actual</th><th class="n">Predicted</th><th class="n">Error</th></tr></thead>
    <tbody>${R.e5_errors.map(r => `<tr style="cursor:pointer" data-id="${r.UNITID}"><td>${esc(r.INSTNM)}</td><td>${esc(r.STABBR)}</td><td>${esc(CONTROL[r.CONTROL])}</td><td class="n">${int(r.UGDS)}</td><td class="n">${pct(r.RET_FT4)}</td><td class="n">${pct(r.predicted)}</td><td class="n" style="color:${r.residual > 0 ? "var(--risk)" : "var(--blue)"}">${signedPts(r.residual)}</td></tr>`).join("")}</tbody></table>
    <p class="note">Positive error: the model expected higher retention than the college reported. Most large errors are small colleges, where a handful of students moves the rate a lot. Click a row to open the college.</p>`;
  $("#e5Errors").addEventListener("click", e => { const tr = e.target.closest("tr[data-id]"); if (tr) location.hash = "college-" + tr.dataset.id; });
}

/* ------------------------------------------------------------ boot */
async function boot() {
  initTheme();
  try {
    const [meta, colleges, results] = await Promise.all([api("/api/meta"), api("/api/colleges"), api("/api/results")]);
    S.meta = meta; S.results = results;
    meta.features.forEach(m => { S.fmeta[m.name] = m; });
    S.colleges = colleges.map(c => ({ ...c, _hay: `${c.name} ${c.city} ${c.state}`.toLowerCase() }));
    S.colleges.forEach(c => S.byId.set(c.id, c));
  } catch (e) {
    $("#loading").innerHTML = `Could not reach the server (${esc(e.message)}). Is <code>python -m app.server</code> running?`;
    return;
  }
  $("#loading").remove();
  renderOverview(); initSearch(); initWhatIf(); initWatchlist(); renderEvidence();
  window.addEventListener("hashchange", route);
  route();
}
boot();
})();
