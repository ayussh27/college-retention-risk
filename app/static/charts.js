/* Small SVG chart helpers. Colors come from CSS variables so charts follow the theme.
   Each helper draws at the container's real width; app.js redraws on resize. */
const Charts = (() => {
  const NS = "http://www.w3.org/2000/svg";
  const esc = s => String(s).replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
  const width = el => Math.max(280, el.clientWidth || el.parentElement.clientWidth || 600);
  const scale = (d0, d1, r0, r1) => v => r0 + (v - d0) / ((d1 - d0) || 1) * (r1 - r0);
  const niceTicks = (lo, hi, n = 5) => {
    const span = hi - lo || 1, step0 = span / n, mag = Math.pow(10, Math.floor(Math.log10(step0)));
    const step = [1, 2, 2.5, 5, 10].map(m => m * mag).find(s => span / s <= n) || mag * 10;
    const out = [];
    for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(10));
    return out;
  };
  const put = (el, w, h, body) => { el.innerHTML = `<svg xmlns="${NS}" viewBox="0 0 ${w} ${h}" width="${w}" height="${h}" role="img">${body}</svg>`; };

  /* Horizontal bars. items: {label, value, err, color, sub} */
  function barsH(el, items, o = {}) {
    const w = width(el), row = o.row || 30, labelW = Math.min(o.labelW || 190, w * 0.42);
    const top = 6, h = top + items.length * row + 22, right = 64;
    const vals = items.map(d => d.value + (d.err || 0));
    const lo = o.min ?? Math.min(0, ...items.map(d => d.value - (d.err || 0)));
    const hi = o.max ?? Math.max(...vals);
    const x = scale(lo, hi, labelW, w - right);
    let s = "";
    niceTicks(lo, hi, 4).forEach(t => {
      s += `<line class="grid" x1="${x(t)}" x2="${x(t)}" y1="${top}" y2="${h - 18}"/>`;
      s += `<text x="${x(t)}" y="${h - 4}" text-anchor="middle">${esc(o.tick ? o.tick(t) : t)}</text>`;
    });
    if (o.ref != null) s += `<line x1="${x(o.ref)}" x2="${x(o.ref)}" y1="${top}" y2="${h - 18}" stroke="var(--ink)" stroke-dasharray="3 3"/>`;
    items.forEach((d, i) => {
      const y = top + i * row, bh = row * 0.56, x0 = x(Math.max(lo, 0)), x1 = x(d.value);
      const col = d.color || "var(--accent)";
      s += `<g><title>${esc(d.label)}: ${esc(o.fmt ? o.fmt(d.value) : d.value)}${d.err ? " ± " + esc(o.fmt ? o.fmt(d.err) : d.err) : ""}</title>`;
      s += `<text class="lbl" x="${labelW - 10}" y="${y + row / 2 + 4}" text-anchor="end">${esc(d.label)}</text>`;
      s += `<rect x="${Math.min(x0, x1)}" y="${y + (row - bh) / 2}" width="${Math.max(1, Math.abs(x1 - x0))}" height="${bh}" rx="4" fill="${col}"/>`;
      if (d.err) {
        const a = x(d.value - d.err), b = x(d.value + d.err), cy = y + row / 2;
        s += `<line x1="${a}" x2="${b}" y1="${cy}" y2="${cy}" stroke="var(--ink)" stroke-width="1.5"/>`;
        s += `<line x1="${a}" x2="${a}" y1="${cy - 4}" y2="${cy + 4}" stroke="var(--ink)"/><line x1="${b}" x2="${b}" y1="${cy - 4}" y2="${cy + 4}" stroke="var(--ink)"/>`;
      }
      s += `<text class="val" x="${Math.max(x1, x0, d.err ? x(d.value + d.err) : 0) + 6}" y="${y + row / 2 + 4}">${esc(o.fmt ? o.fmt(d.value) : d.value)}</text></g>`;
    });
    put(el, w, h, s);
  }

  /* Paired horizontal bars: rows {label, a, b}; names [aName, bName] */
  function pairedH(el, rows, o = {}) {
    const w = width(el), row = 34, labelW = Math.min(o.labelW || 170, w * 0.4), top = 4, right = 56;
    const h = top + rows.length * row + 22;
    const hi = o.max ?? Math.max(...rows.flatMap(r => [r.a, r.b]).filter(v => v != null));
    const x = scale(0, hi, labelW, w - right);
    let s = "";
    niceTicks(0, hi, 4).forEach(t => {
      s += `<line class="grid" x1="${x(t)}" x2="${x(t)}" y1="${top}" y2="${h - 18}"/><text x="${x(t)}" y="${h - 4}" text-anchor="middle">${esc(o.tick ? o.tick(t) : t)}</text>`;
    });
    rows.forEach((r, i) => {
      const y = top + i * row;
      s += `<text class="lbl" x="${labelW - 10}" y="${y + row / 2 + 4}" text-anchor="end">${esc(r.label)}</text>`;
      [["a", 0, "var(--accent)"], ["b", 1, "var(--blue)"]].forEach(([k, j, c]) => {
        if (r[k] == null) return;
        const by = y + 5 + j * 12;
        s += `<g><title>${esc(r.label)} · ${esc(o.names[j])}: ${esc(o.fmt(r[k]))}</title><rect x="${labelW}" y="${by}" width="${Math.max(1, x(r[k]) - labelW)}" height="10" rx="3" fill="${c}"/>`;
        s += `<text class="val" x="${x(r[k]) + 5}" y="${by + 9}">${esc(o.fmt(r[k]))}</text></g>`;
      });
    });
    put(el, w, h, s);
  }

  /* Histogram with a shaded region below `cut` and optional markers [{x, label}] */
  function histogram(el, counts, edges, o = {}) {
    const w = width(el), h = o.height || 220, L = 36, B = 28, T = 14, Rr = 10;
    const x = scale(edges[0], edges[edges.length - 1], L, w - Rr);
    const ymax = Math.max(...counts);
    const y = scale(0, ymax, h - B, T);
    let s = "";
    niceTicks(0, ymax, 4).forEach(t => { s += `<line class="grid" x1="${L}" x2="${w - Rr}" y1="${y(t)}" y2="${y(t)}"/><text x="${L - 6}" y="${y(t) + 4}" text-anchor="end">${t}</text>`; });
    if (o.cut != null) s += `<rect x="${x(edges[0])}" y="${T}" width="${x(o.cut) - x(edges[0])}" height="${h - B - T}" fill="var(--risk-soft)" opacity=".7"/>`;
    counts.forEach((c, i) => {
      const x0 = x(edges[i]) + 1, x1 = x(edges[i + 1]) - 1, mid = (edges[i] + edges[i + 1]) / 2;
      const col = o.cut != null && mid <= o.cut ? "var(--risk)" : "var(--accent)";
      s += `<rect x="${x0}" y="${y(c)}" width="${Math.max(1, x1 - x0)}" height="${h - B - y(c)}" rx="2" fill="${col}"><title>${Math.round(edges[i] * 100)}–${Math.round(edges[i + 1] * 100)}%: ${c} colleges</title></rect>`;
    });
    niceTicks(edges[0], edges[edges.length - 1], 8).forEach(t => { s += `<text x="${x(t)}" y="${h - 8}" text-anchor="middle">${Math.round(t * 100)}%</text>`; });
    (o.markers || []).forEach(m => {
      s += `<line x1="${x(m.x)}" x2="${x(m.x)}" y1="${T - 4}" y2="${h - B}" stroke="var(--ink)" stroke-width="1.5" stroke-dasharray="${m.dash || ""}"/>`;
      s += `<text class="lbl" x="${x(m.x) + (m.anchor === "end" ? -6 : 6)}" y="${T + 8}" text-anchor="${m.anchor || "start"}">${esc(m.label)}</text>`;
    });
    put(el, w, h, s);
  }

  /* Line chart. series: {x:[], y:[], color, dash, label, points}; o: xfmt, yfmt, marker {x,label}, diag */
  function line(el, series, o = {}) {
    const w = width(el), h = o.height || 240, L = 48, B = 34, T = 12, Rr = 14;
    const xs = series.flatMap(s => s.x), ys = series.flatMap(s => s.y).filter(v => v != null);
    const x0 = o.xmin ?? Math.min(...xs), x1 = o.xmax ?? Math.max(...xs);
    let y0 = o.ymin ?? Math.min(...ys), y1 = o.ymax ?? Math.max(...ys);
    if (o.ymin == null) { const pad = (y1 - y0) * 0.08 || 0.01; y0 -= pad; y1 += pad; }
    const x = scale(x0, x1, L, w - Rr), y = scale(y0, y1, h - B, T);
    let s = "";
    niceTicks(y0, y1, 4).forEach(t => { s += `<line class="grid" x1="${L}" x2="${w - Rr}" y1="${y(t)}" y2="${y(t)}"/><text x="${L - 6}" y="${y(t) + 4}" text-anchor="end">${esc(o.yfmt ? o.yfmt(t) : t)}</text>`; });
    niceTicks(x0, x1, Math.max(3, Math.floor(w / 110))).forEach(t => { s += `<text x="${x(t)}" y="${h - 14}" text-anchor="middle">${esc(o.xfmt ? o.xfmt(t) : t)}</text>`; });
    s += `<line class="axis" x1="${L}" x2="${w - Rr}" y1="${h - B}" y2="${h - B}"/>`;
    if (o.xlabel) s += `<text x="${(L + w - Rr) / 2}" y="${h}" text-anchor="middle">${esc(o.xlabel)}</text>`;
    if (o.diag) s += `<line x1="${x(Math.max(x0, y0))}" y1="${y(Math.max(x0, y0))}" x2="${x(Math.min(x1, y1))}" y2="${y(Math.min(x1, y1))}" stroke="var(--faint)" stroke-dasharray="4 4"/>`;
    series.forEach(sr => {
      const pts = sr.x.map((v, i) => [v, sr.y[i]]).filter(p => p[1] != null);
      const d = pts.map((p, i) => `${i ? "L" : "M"}${x(p[0]).toFixed(1)},${y(p[1]).toFixed(1)}`).join("");
      if (sr.area) s += `<path d="${d}L${x(pts[pts.length - 1][0])},${h - B}L${x(pts[0][0])},${h - B}Z" fill="${sr.color}" opacity=".12"/>`;
      s += `<path d="${d}" fill="none" stroke="${sr.color}" stroke-width="${sr.width || 2.2}" stroke-dasharray="${sr.dash || ""}" stroke-linejoin="round"/>`;
      if (sr.points) pts.forEach(p => { s += `<circle cx="${x(p[0])}" cy="${y(p[1])}" r="${sr.r || 4}" fill="${sr.color}" stroke="var(--surface)" stroke-width="1.5"><title>${esc(sr.label || "")} ${esc(o.xfmt ? o.xfmt(p[0]) : p[0])}: ${esc(o.yfmt ? o.yfmt(p[1]) : p[1])}</title></circle>`; });
    });
    if (o.marker) {
      const mx = x(o.marker.x);
      s += `<line x1="${mx}" x2="${mx}" y1="${T}" y2="${h - B}" stroke="var(--ink)" stroke-width="1.5" stroke-dasharray="3 3"/>`;
      if (o.marker.y != null) s += `<circle cx="${mx}" cy="${y(o.marker.y)}" r="5.5" fill="var(--ink)" stroke="var(--surface)" stroke-width="2"/>`;
      if (o.marker.label) s += `<text class="lbl" x="${mx + (mx > w * 0.7 ? -8 : 8)}" y="${T + 12}" text-anchor="${mx > w * 0.7 ? "end" : "start"}">${esc(o.marker.label)}</text>`;
    }
    put(el, w, h, s);
  }

  return { barsH, pairedH, histogram, line, niceTicks };
})();
