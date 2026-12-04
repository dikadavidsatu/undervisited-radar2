// SPDX-License-Identifier: MIT
// Undervisited Radar: Rank the Next Roblox Breakout
//
// Forecaster for make.fun's Undervisited Radar bounty. Reads one snapshot
// from /input/<id>.in and writes {"ranked": [...]} to /output/<id>.out.
//
// Model: an ensemble of two models fitted on the 12 public practice
// snapshots (logistic regression on breakout, and a regression of the
// log 30-day future visit rate turned into a breakout probability).
// The week regime (quiet / normal / viral / nothing broke out) is inferred
// from the median log-linear slope of every game's daily series, which
// separates the four regimes cleanly on the practice data; the list length
// follows the regime (0 / 3 / 6 / 10 picks).
//
// Fully synchronous: fs.readFileSync / writeFileSync only, no network,
// no randomness, deterministic output.

import * as fs from "node:fs";

interface Game {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
}

// Feature order (must match the fitted weight vectors below).
const FEATS: string[] = [
  "loglast3", "logmed3", "logt3", "logmed5", "loglast7", "slope", "slope7",
  "slope5", "curve", "logspike", "maxpos", "fav", "sess", "logage",
  "logvisits", "logneed", "nz", "logjump", "loglastprev", "loggrow",
  "drift", "recjump", "slope7_fav", "slope7_sess", "loglast3_fav",
  "slope_age", "slope3", "updays7", "updays14", "loglast_max",
  "secondmax_ratio", "launch", "loglast3_slope7", "fav_per_day",
  "sess_fav", "logneed_slope7", "age_nz",
];

// --- Logistic regression on breakout (fitted on the 12 practice snapshots,
// L2 lambda 1.0; first entry is the intercept) ---
const LR_W: number[] = [
  -5.1454, 0.4242, 0.0455, 0.1105, 0.2882, 0.3633, -0.0852, 0.0617,
  0.0227, -0.0285, -0.4419, 0.1117, 0.0922, 0.2684, -0.235, 0.2496,
  0.1519, 0.0567, -0.0717, 0.5028, 0.578, 0.4773, 0.1085, 0.1755,
  0.2422, 0.5136, -0.5093, 0.0563, 0.3062, 0.5638, 0.1804, 0.1321,
  -0.0567, 0.0696, -0.2903, -0.2277, 0.0694, -0.0066,
];
const LR_MU: number[] = [
  4.7122, 4.5684, 4.4631, 4.3511, 4.6248, 0.1235, 0.1791, 0.2015,
  0.0897, 0.6744, 0.5798, 0.0525, 13.8987, 3.5728, 8.0603, 8.0458,
  0.8523, 1.1369, 0.1549, 0.182, 1.0857, 0.3611, 0.0945, 0.2422,
  0.2481, 0.2435, 0.1715, 0.4346, 0.4095, -0.516, 0.819, 0.1477,
  1.0857, 0.1377, 0.8678, 1.4483, 3.3987,
];
const LR_SD: number[] = [
  1.5461, 1.6632, 1.6335, 1.8094, 1.5022, 0.2043, 0.4147, 0.5458,
  0.5376, 0.826, 0.3625, 0.0298, 7.7481, 1.5817, 1.315, 0.0715,
  0.2877, 2.2235, 0.9784, 0.3316, 0.1607, 1.239, 0.253, 0.6557,
  0.1686, 0.7223, 0.7339, 0.1897, 0.1732, 0.6263, 0.2114, 0.2877,
  2.5637, 0.2593, 0.8429, 3.35, 1.819,
];

// --- OLS regression of log future daily rate (same features, L2 lambda 1.0;
// first entry is the intercept; sigma is the residual std) ---
const OLS_C: number[] = [
  4.607, 1.6259, -0.7263, 1.1083, 1.1449, -1.5018, 0.255, 0.36,
  -0.1581, -0.0186, -0.3762, 0.0645, -0.0321, 0.0766, -1.8819,
  -0.0055, -0.0288, 0.1787, -0.0236, 0.1539, 0.3743, 0.1097,
  0.357, 0.04, 0.14, 0.2168, -0.7738, 0.4642, 0.0645, 0.1987,
  -0.1583, 0.0156, -0.1787, -0.4321, -0.1381, -0.0803, 0.5686,
  1.9636,
];
const OLS_MU: number[] = [
  4.7122, 4.5684, 4.4631, 4.3511, 4.6248, 0.1235, 0.1791, 0.2015,
  0.0897, 0.6744, 0.5798, 0.0525, 13.8987, 3.5728, 8.0603, 8.0458,
  0.8523, 1.1369, 0.1549, 0.182, 1.0857, 0.3611, 0.0945, 0.2422,
  0.2481, 0.2435, 0.1715, 0.4346, 0.4095, -0.516, 0.819, 0.1477,
  1.0857, 0.1377, 0.8678, 1.4483, 3.3987,
];
const OLS_SD: number[] = [
  1.5461, 1.6632, 1.6335, 1.8094, 1.5022, 0.2043, 0.4147, 0.5458,
  0.5376, 0.826, 0.3625, 0.0298, 7.7481, 1.5817, 1.315, 0.0715,
  0.2877, 2.2235, 0.9784, 0.3316, 0.1607, 1.239, 0.253, 0.6557,
  0.1686, 0.7223, 0.7339, 0.1897, 0.1732, 0.6263, 0.2114, 0.2877,
  2.5637, 0.2593, 0.8429, 3.35, 1.819,
];
const OLS_SIGMA: number = 0.6399;

function median(xs: number[]): number {
  const s: number[] = xs.slice().sort((a, b) => a - b);
  const n: number = s.length;
  if (n === 0) return 0;
  const m: number = Math.floor(n / 2);
  return n % 2 === 1 ? s[m] : (s[m - 1] + s[m]) / 2;
}

function mean(xs: number[]): number {
  let t: number = 0;
  for (let i: number = 0; i < xs.length; i++) t += xs[i];
  return xs.length === 0 ? 0 : t / xs.length;
}

// Slope of log(daily + 1) against day index (log-linear growth fit).
function loglin(d: number[]): number {
  const n: number = d.length;
  if (n < 2) return 0;
  const ys: number[] = new Array<number>(n);
  let mx: number = 0;
  let my: number = 0;
  for (let i: number = 0; i < n; i++) {
    mx += i;
    ys[i] = Math.log(d[i] + 1);
    my += ys[i];
  }
  mx /= n;
  my /= n;
  let sxy: number = 0;
  let sxx: number = 0;
  for (let i: number = 0; i < n; i++) {
    const dx: number = i - mx;
    sxy += dx * (ys[i] - my);
    sxx += dx * dx;
  }
  return sxx === 0 ? 0 : sxy / sxx;
}

function argmaxFirst(d: number[]): number {
  let bi: number = 0;
  for (let i: number = 1; i < d.length; i++) if (d[i] > d[bi]) bi = i;
  return bi;
}

function gameFeatures(g: Game, drift: number): number[] {
  const d: number[] = g.daily_visits;
  const n: number = d.length;
  const last3: number[] = d.slice(-3);
  const last5: number[] = d.slice(-5);
  const last7: number[] = d.slice(-7);
  const last3m: number = mean(last3);
  const last7m: number = mean(last7);
  const allm: number = mean(d);
  const med3: number = median(last3);
  const med5: number = median(last5);
  const med: number = median(d);
  let mx3: number = last3[0];
  for (let i: number = 1; i < last3.length; i++) if (last3[i] > mx3) mx3 = last3[i];
  const t3: number = (last3m * last3.length - mx3) / 2;
  const slope: number = loglin(d);
  const slope7: number = loglin(last7);
  const slope5: number = loglin(last5);
  const slopeFirst: number = loglin(d.slice(0, 7));
  const curve: number = slope7 - slopeFirst;
  let mx: number = d[0];
  for (let i: number = 1; i < n; i++) if (d[i] > mx) mx = d[i];
  const spike: number = med > 0 ? mx / med : 1;
  const maxpos: number = n > 1 ? argmaxFirst(d) / (n - 1) : 0;
  const fav: number = g.visits > 0 ? g.favorites / g.visits : 0;
  const sess: number = g.avg_session_min;
  const logage: number = Math.log(g.days_since_release);
  const logvisits: number = Math.log(g.visits + 1);
  const gap: number = Math.max(1, 100000 - g.visits);
  const need: number = gap / 30;
  const logneed: number = Math.log(need);
  let nzc: number = 0;
  for (let i: number = 0; i < n; i++) if (d[i] > 0) nzc++;
  const nz: number = nzc / 14;
  const last: number = d[n - 1];
  const prev: number = n >= 2 ? d[n - 2] : 0;
  const priorMed: number = median(d.slice(0, n - 1));
  const logjump: number = Math.log(last + 1) - Math.log(priorMed + 1);
  const loglastprev: number = Math.log(last + 1) - Math.log(prev + 1);
  const loggrow: number = allm > 0 ? Math.log(last7m / allm) : 0;
  const loglast3: number = Math.log(last3m + 1);
  const logmed3: number = Math.log(med3 + 1);
  const logt3: number = Math.log(t3 + 1);
  const logmed5: number = Math.log(med5 + 1);
  const loglast7: number = Math.log(last7m + 1);
  const recjump: number = loglast3 - logmed5;
  const slope3: number = loglin(last3);
  let up7: number = 0;
  const up7start: number = Math.max(0, n - 7);
  for (let i: number = up7start; i < n - 1; i++) if (d[i + 1] > d[i]) up7++;
  const updays7: number = up7 / 6;
  let up14: number = 0;
  for (let i: number = 0; i < n - 1; i++) if (d[i + 1] > d[i]) up14++;
  const updays14: number = up14 / Math.max(1, n - 1);
  const loglastMax: number = Math.log(last + 1) - Math.log(mx + 1);
  const srt: number[] = d.slice().sort((a, b) => a - b);
  const secondMaxRatio: number = mx > 0 ? srt[n - 2] / mx : 0;
  const launch: number = (14 - nzc) / 14;
  const favPerDay: number = g.favorites / Math.max(1, g.days_since_release) / 100;
  return [
    loglast3, logmed3, logt3, logmed5, loglast7, slope, slope7,
    slope5, curve, Math.log(spike), maxpos, fav, sess, logage,
    logvisits, logneed, nz, logjump, loglastprev, loggrow,
    drift, recjump, slope7 * fav * 10, slope7 * sess / 10,
    loglast3 * fav, slope7 * logage, slope3, updays7, updays14,
    loglastMax, secondMaxRatio, launch, loglast3 * slope7,
    favPerDay, sess * fav, logneed * slope7, logage * nz,
  ];
}

function sigmoid(z: number): number {
  if (z > 30) return 1;
  if (z < -30) return 0;
  return 1 / (1 + Math.exp(-z));
}

function lrProb(x: number[]): number {
  let z: number = LR_W[0];
  for (let i: number = 0; i < FEATS.length; i++) {
    z += LR_W[i + 1] * ((x[i] - LR_MU[i]) / LR_SD[i]);
  }
  return sigmoid(z);
}

// Error function (Abramowitz-Stegun 7.1.26, |eps| < 1.5e-7).
function erf(v: number): number {
  const sign: number = v < 0 ? -1 : 1;
  const a: number = Math.abs(v);
  const t: number = 1 / (1 + 0.3275911 * a);
  const y: number =
    1 -
    (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t -
      0.284496736) *
      t +
      0.254829592) *
      t *
      Math.exp(-a * a);
  return sign * y;
}

function normCdf(v: number): number {
  return 0.5 * (1 + erf(v / Math.SQRT2));
}

// P(future 30-day visits >= gap) from the OLS log-rate model.
function olsProb(x: number[]): number {
  let mu: number = OLS_C[0];
  for (let i: number = 0; i < FEATS.length; i++) {
    mu += OLS_C[i + 1] * ((x[i] - OLS_MU[i]) / OLS_SD[i]);
  }
  const logneed: number = x[15];
  return normCdf((mu - logneed) / OLS_SIGMA);
}

function ensembleProb(x: number[]): number {
  return 0.5 * lrProb(x) + 0.5 * olsProb(x);
}

function regimeOf(medSlopeAll: number, driftAll: number): string {
  if (medSlopeAll < -0.008) return "nothing";
  if (medSlopeAll < -0.005 && driftAll < 1.08) return "nothing";
  if (medSlopeAll < 0.005) return "quiet";
  if (medSlopeAll < 0.022) return "normal";
  return "viral";
}

function main(): void {
  const inFiles: string[] = fs
    .readdirSync("/input")
    .filter((f: string) => f.endsWith(".in"))
    .sort();
  const inName: string = inFiles.length > 0 ? inFiles[0] : "answer.in";
  const id: string = inName.replace(/\.in$/, "");
  const snap: { games: Game[] } = JSON.parse(
    fs.readFileSync("/input/" + inName, "utf8"),
  );
  const games: Game[] = snap.games;
  // Platform drift from established games (visits >= 25000).
  let estFirst7: number = 0;
  let estLast7: number = 0;
  let allFirst7: number = 0;
  let allLast7: number = 0;
  const slopesAll: number[] = new Array<number>(games.length);
  for (let gi: number = 0; gi < games.length; gi++) {
    const g: Game = games[gi];
    const d: number[] = g.daily_visits;
    slopesAll[gi] = loglin(d);
    let f7: number = 0;
    let l7: number = 0;
    for (let i: number = 0; i < 7 && i < d.length; i++) f7 += d[i];
    for (let i: number = Math.max(0, d.length - 7); i < d.length; i++) l7 += d[i];
    allFirst7 += f7;
    allLast7 += l7;
    if (g.visits >= 25000) {
      estFirst7 += f7;
      estLast7 += l7;
    }
  }
  const drift: number = estFirst7 > 0 ? estLast7 / estFirst7 : 1;
  const driftAll: number = allFirst7 > 0 ? allLast7 / allFirst7 : 1;
  const medSlopeAll: number = median(slopesAll);
  const regime: string = regimeOf(medSlopeAll, driftAll);
  const kByRegime: { [key: string]: number } = {
    nothing: 0,
    quiet: 3,
    normal: 6,
    viral: 10,
  };
  const k: number = kByRegime[regime];
  const scored: { id: string; p: number }[] = [];
  for (let gi: number = 0; gi < games.length; gi++) {
    const g: Game = games[gi];
    if (g.visits >= 25000) continue;
    const x: number[] = gameFeatures(g, drift);
    scored.push({ id: g.id, p: ensembleProb(x) });
  }
  scored.sort((a, b) => (b.p - a.p !== 0 ? b.p - a.p : a.id < b.id ? -1 : 1));
  const ranked: string[] = [];
  for (let i: number = 0; i < Math.min(k, scored.length); i++) ranked.push(scored[i].id);
  fs.mkdirSync("/output", { recursive: true });
  fs.writeFileSync("/output/" + id + ".out", JSON.stringify({ ranked: ranked }) + "\n");
}

main();
