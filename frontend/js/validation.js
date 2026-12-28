// Validation log: camera estimate vs. a reference device (fingertip pulse oximeter).
// Stored only in this browser (localStorage); export as CSV for validation/analyze.py.

const KEY = 'hiperpulse.validation.v1';
export const CSV_HEADER = ['timestamp', 'participant', 'mode', 'condition', 'estimate_bpm',
  'reference_bpm', 'quality', 'accepted_fraction', 'snr_db', 'device', 'compared', 'rough_bpm', 'weak_bpm'];

export function load() {
  try { return JSON.parse(localStorage.getItem(KEY) || '[]'); } catch { return []; }
}

function save(rows) {
  try { localStorage.setItem(KEY, JSON.stringify(rows)); } catch { /* storage unavailable */ }
}

export function add(row) { const rows = load(); rows.push(row); save(rows); return rows; }
export function remove(i) { const rows = load(); rows.splice(i, 1); save(rows); return rows; }
export function clear() { save([]); return []; }

export function stats(rows) {
  const p = rows.filter((r) => r.estimate_bpm != null && r.reference_bpm != null)
    .map((r) => ({ est: +r.estimate_bpm, ref: +r.reference_bpm, mode: r.mode }));
  const n = p.length;
  if (!n) return { n: 0, pairs: p };
  const err = p.map((x) => x.est - x.ref);
  const mae = err.reduce((s, e) => s + Math.abs(e), 0) / n;
  const rmse = Math.sqrt(err.reduce((s, e) => s + e * e, 0) / n);
  const mape = (100 * p.reduce((s, x) => s + Math.abs(x.est - x.ref) / x.ref, 0)) / n;
  const bias = err.reduce((s, e) => s + e, 0) / n;
  const sd = n > 1 ? Math.sqrt(err.reduce((s, e) => s + (e - bias) ** 2, 0) / (n - 1)) : 0;
  let r = null;
  if (n > 2) {
    const me = p.reduce((s, x) => s + x.est, 0) / n, mr = p.reduce((s, x) => s + x.ref, 0) / n;
    let num = 0, de = 0, dr = 0;
    for (const x of p) { num += (x.est - me) * (x.ref - mr); de += (x.est - me) ** 2; dr += (x.ref - mr) ** 2; }
    r = de > 0 && dr > 0 ? num / Math.sqrt(de * dr) : null;
  }
  return { n, mae, rmse, mape, bias, sd, loaLo: bias - 1.96 * sd, loaHi: bias + 1.96 * sd, r, pairs: p,
    within5: (100 * err.filter((e) => Math.abs(e) <= 5).length) / n };
}

const esc = (v) => {
  const s = v == null ? '' : String(v);
  return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
};

export function toCsv(rows) {
  return [CSV_HEADER.join(','), ...rows.map((r) => CSV_HEADER.map((k) => esc(r[k])).join(','))].join('\n');
}
