// Small dependency-free canvas charts. Colours come from CSS custom properties.

const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

function setup(canvas) {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  ctx.font = '12px system-ui, -apple-system, "Segoe UI", sans-serif';
  return { ctx, w, h };
}

export const levelColor = (lvl) => css(`--q-${lvl || 'none'}`) || '#888';

function waveLine(ctx, ys, w, h) {
  let mx = 0; for (const v of ys) mx = Math.max(mx, Math.abs(v));
  mx = mx || 1;
  ctx.beginPath();
  ys.forEach((v, i) => {
    const x = (i / (ys.length - 1)) * w, y = h / 2 - (v / mx) * (h * 0.42);
    i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
  });
  ctx.stroke();
}

/** Pulse waveform. `overlay` (optional) is drawn dashed on top, e.g. a stress-test copy. */
export function drawWave(canvas, ys, level, overlay) {
  const { ctx, w, h } = setup(canvas);
  if (!ys || ys.length < 2) return;
  // One calm line in the pulse colour; muted when the signal is not trusted.
  ctx.strokeStyle = level === 'poor' ? css('--faint') : css('--trace');
  ctx.lineWidth = 1.75; ctx.lineJoin = 'round'; ctx.lineCap = 'round';
  waveLine(ctx, ys, w, h);
  if (overlay && overlay.length > 1) {
    ctx.strokeStyle = css('--q-fair'); ctx.lineWidth = 1.5; ctx.setLineDash([4, 4]);
    waveLine(ctx, overlay, w, h);
    ctx.setLineDash([]);
  }
}

function specLine(ctx, bpm, power, X, h, pad, lo, hi) {
  let mx = 0; power.forEach((p, i) => { if (bpm[i] >= lo && bpm[i] <= hi) mx = Math.max(mx, p); });
  mx = mx || 1;
  ctx.beginPath();
  let started = false;
  bpm.forEach((b, i) => {
    if (b < lo || b > hi) return;
    const x = X(b), y = (h - pad) - (power[i] / mx) * (h - pad - 6);
    started ? ctx.lineTo(x, y) : (ctx.moveTo(x, y), started = true);
  });
  ctx.stroke();
}

/** Power spectrum with the 42-180 bpm band shaded. `overlay` = {bpm, power} drawn dashed. */
export function drawSpectrum(canvas, bpm, power, markBpm, overlay) {
  const { ctx, w, h } = setup(canvas);
  if (!bpm || !bpm.length) return;
  const lo = 30, hi = 240, pad = 16;
  const X = (b) => ((b - lo) / (hi - lo)) * w;
  ctx.fillStyle = css('--band'); ctx.fillRect(X(42), 0, X(180) - X(42), h - pad);
  ctx.strokeStyle = css('--text'); ctx.lineWidth = 1.25;
  specLine(ctx, bpm, power, X, h, pad, lo, hi);
  if (overlay?.bpm?.length) {
    ctx.strokeStyle = css('--q-fair'); ctx.lineWidth = 1.5; ctx.setLineDash([4, 4]);
    specLine(ctx, overlay.bpm, overlay.power, X, h, pad, lo, hi);
    ctx.setLineDash([]);
  }
  ctx.fillStyle = css('--muted');
  for (const t of [60, 90, 120, 150, 180, 210]) ctx.fillText(String(t), X(t) - 8, h - 3);
  if (markBpm) {
    ctx.strokeStyle = css('--trace'); ctx.setLineDash([3, 3]);
    ctx.beginPath(); ctx.moveTo(X(markBpm), 0); ctx.lineTo(X(markBpm), h - pad); ctx.stroke();
    ctx.setLineDash([]);
  }
}

/** Per-window HR estimates coloured by quality, optional reference line. */
export function drawTimeline(canvas, windows, refBpm) {
  const { ctx, w, h } = setup(canvas);
  const vals = windows.filter((x) => x.hr != null).map((x) => x.hr);
  if (refBpm) vals.push(refBpm);
  if (!vals.length) { ctx.fillStyle = css('--muted'); ctx.fillText('No estimates', 8, 16); return; }
  const lo = Math.floor(Math.min(...vals) / 10) * 10 - 5, hi = Math.ceil(Math.max(...vals) / 10) * 10 + 5;
  const tMax = Math.max(...windows.map((x) => x.t_end));
  const tMin = Math.min(...windows.map((x) => x.t_end));
  const L = 34, B = 18;
  const X = (t) => L + ((t - tMin) / Math.max(1, tMax - tMin)) * (w - L - 8);
  const Y = (v) => (h - B) - ((v - lo) / (hi - lo)) * (h - B - 8);
  ctx.strokeStyle = css('--grid'); ctx.fillStyle = css('--muted');
  for (let v = Math.ceil(lo / 10) * 10; v <= hi; v += 10) {
    ctx.beginPath(); ctx.moveTo(L, Y(v)); ctx.lineTo(w, Y(v)); ctx.stroke();
    ctx.fillText(String(v), 4, Y(v) + 4);
  }
  ctx.fillText('time (s) →', w - 64, h - 4);
  if (refBpm) {
    ctx.strokeStyle = css('--text'); ctx.setLineDash([5, 4]);
    ctx.beginPath(); ctx.moveTo(L, Y(refBpm)); ctx.lineTo(w, Y(refBpm)); ctx.stroke(); ctx.setLineDash([]);
    ctx.fillStyle = css('--text'); ctx.fillText('reference', w - 60, Y(refBpm) - 4);
  }
  for (const x of windows) {
    if (x.hr == null) continue;
    ctx.fillStyle = levelColor(x.level);
    ctx.beginPath(); ctx.arc(X(x.t_end), Y(x.hr), x.level === 'poor' ? 2.5 : 4, 0, 2 * Math.PI); ctx.fill();
  }
}

/** Bland-Altman: mean of (est, ref) vs (est - ref) with bias and 95% limits. */
export function drawBlandAltman(canvas, pairs, stats) {
  const { ctx, w, h } = setup(canvas);
  if (!pairs.length) { ctx.fillStyle = css('--muted'); ctx.fillText('Add sessions with a reference reading to see the plot', 8, 18); return; }
  const xs = pairs.map((p) => (p.est + p.ref) / 2), ds = pairs.map((p) => p.est - p.ref);
  const lim = Math.max(10, ...ds.map(Math.abs), Math.abs(stats.loaHi || 0), Math.abs(stats.loaLo || 0)) * 1.15;
  const x0 = Math.min(...xs) - 5, x1 = Math.max(...xs) + 5;
  const L = 36, B = 22;
  const X = (v) => L + ((v - x0) / (x1 - x0 || 1)) * (w - L - 10);
  const Y = (d) => (h - B) / 2 - (d / lim) * ((h - B) / 2 - 8);
  ctx.strokeStyle = css('--grid'); ctx.fillStyle = css('--muted');
  for (const d of [-lim * 0.75, 0, lim * 0.75]) {
    const v = Math.round(d);
    ctx.beginPath(); ctx.moveTo(L, Y(v)); ctx.lineTo(w, Y(v)); ctx.stroke();
    ctx.fillText(String(v), 4, Y(v) + 4);
  }
  ctx.fillText('mean of camera & reference (bpm) →', L, h - 5);
  const line = (d, label, dash) => {
    ctx.strokeStyle = css('--accent'); ctx.setLineDash(dash);
    ctx.beginPath(); ctx.moveTo(L, Y(d)); ctx.lineTo(w, Y(d)); ctx.stroke(); ctx.setLineDash([]);
    ctx.fillStyle = css('--accent'); ctx.fillText(`${label} ${d.toFixed(1)}`, w - 92, Y(d) - 4);
  };
  line(stats.bias, 'bias', []);
  if (pairs.length > 2) { line(stats.loaHi, '+1.96SD', [4, 4]); line(stats.loaLo, '-1.96SD', [4, 4]); }
  pairs.forEach((p, i) => {
    ctx.fillStyle = p.mode === 'finger' ? css('--finger') : css('--face');
    ctx.beginPath(); ctx.arc(X(xs[i]), Y(ds[i]), 4, 0, 2 * Math.PI); ctx.fill();
  });
}
