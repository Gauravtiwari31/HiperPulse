// Face regions of interest from MediaPipe Face Landmarker (468/478-point mesh) and
// per-frame skin colour averaging. Eyes, brows, lips and nostrils are excluded.

// Polygons are rings of landmark indices.
export const ROIS = {
  forehead: [10, 338, 297, 299, 9, 69, 67, 109],
  leftCheek: [117, 118, 101, 36, 205, 187, 123],
  rightCheek: [346, 347, 330, 266, 425, 411, 352],
};
const NOSE_TIP = 1;
const EYE_L = 33;
const EYE_R = 263;
const SHRINK = 0.85; // pull each polygon towards its centroid to stay off hair/brows/edges

export function polygonPx(landmarks, idx, w, h) {
  const pts = idx.map((i) => [landmarks[i].x * w, landmarks[i].y * h]);
  const cx = pts.reduce((s, p) => s + p[0], 0) / pts.length;
  const cy = pts.reduce((s, p) => s + p[1], 0) / pts.length;
  return pts.map(([x, y]) => [cx + (x - cx) * SHRINK, cy + (y - cy) * SHRINK]);
}

// Skin test in YCrCb (Chai & Ngan 1999 ranges) plus clipping rejection.
function isSkin(r, g, b) {
  const y = 0.299 * r + 0.587 * g + 0.114 * b;
  const cr = (r - y) * 0.713 + 128;
  const cb = (b - y) * 0.564 + 128;
  return cr >= 133 && cr <= 173 && cb >= 77 && cb <= 127;
}

/** Scanline-fill a polygon and accumulate colour statistics. */
function accumulate(img, poly, acc) {
  const { data, width, height } = img;
  let minY = Infinity, maxY = -Infinity;
  for (const [, y] of poly) { minY = Math.min(minY, y); maxY = Math.max(maxY, y); }
  minY = Math.max(0, Math.ceil(minY)); maxY = Math.min(height - 1, Math.floor(maxY));
  for (let y = minY; y <= maxY; y++) {
    const xs = [];
    for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
      const [xi, yi] = poly[i], [xj, yj] = poly[j];
      if ((yi > y) !== (yj > y)) xs.push(xi + ((y - yi) * (xj - xi)) / (yj - yi));
    }
    xs.sort((a, b) => a - b);
    for (let k = 0; k + 1 < xs.length; k += 2) {
      const x0 = Math.max(0, Math.ceil(xs[k])), x1 = Math.min(width - 1, Math.floor(xs[k + 1]));
      for (let x = x0; x <= x1; x++) {
        const o = (y * width + x) * 4;
        const r = data[o], g = data[o + 1], b = data[o + 2];
        acc.total++;
        acc.lumaSum += 0.299 * r + 0.587 * g + 0.114 * b;
        if (r >= 250 || g >= 250 || b >= 250) { acc.clipped++; continue; }
        if (r <= 5 || g <= 5 || b <= 5) continue;
        acc.all[0] += r; acc.all[1] += g; acc.all[2] += b; acc.nAll++;
        if (isSkin(r, g, b)) { acc.skin[0] += r; acc.skin[1] += g; acc.skin[2] += b; acc.nSkin++; }
      }
    }
  }
}

/**
 * Average the forehead + cheek skin colour for one frame.
 * Returns { rgb:[r,g,b], luma, clip, skinFraction, polys } or null when no usable pixels.
 */
export function sampleFace(img, landmarks) {
  const polys = Object.values(ROIS).map((idx) => polygonPx(landmarks, idx, img.width, img.height));
  const acc = { total: 0, clipped: 0, lumaSum: 0, all: [0, 0, 0], nAll: 0, skin: [0, 0, 0], nSkin: 0 };
  for (const p of polys) accumulate(img, p, acc);
  if (acc.nAll < 30) return null;
  // Fall back to all non-clipped pixels when the skin model rejects most (unusual light).
  const useSkin = acc.nSkin >= 0.2 * acc.nAll;
  const src = useSkin ? acc.skin : acc.all, n = useSkin ? acc.nSkin : acc.nAll;
  return {
    rgb: src.map((v) => v / n),
    luma: acc.lumaSum / acc.total,
    clip: acc.clipped / acc.total,
    skinFraction: acc.nSkin / Math.max(1, acc.nAll),
    polys,
  };
}

/** Head position in pixels and inter-ocular distance, for motion tracking. */
export function headPose(landmarks, w, h) {
  const n = landmarks[NOSE_TIP], l = landmarks[EYE_L], r = landmarks[EYE_R];
  return { x: n.x * w, y: n.y * h, iod: Math.hypot((l.x - r.x) * w, (l.y - r.y) * h) };
}

/** Fingertip mode: centre 50% of the frame, mean RGB and red saturation fraction. */
export function sampleFinger(img) {
  const { data, width, height } = img;
  const x0 = Math.floor(width * 0.25), x1 = Math.floor(width * 0.75);
  const y0 = Math.floor(height * 0.25), y1 = Math.floor(height * 0.75);
  let r = 0, g = 0, b = 0, n = 0, sat = 0;
  for (let y = y0; y < y1; y += 2) {
    for (let x = x0; x < x1; x += 2) {
      const o = (y * width + x) * 4;
      r += data[o]; g += data[o + 1]; b += data[o + 2]; n++;
      if (data[o] >= 255) sat++;
    }
  }
  return { rgb: [r / n, g / n, b / n], sat: sat / n, luma: (0.299 * r + 0.587 * g + 0.114 * b) / n };
}
