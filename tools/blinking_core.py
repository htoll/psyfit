"""
Blinking analysis: the numerical part (used by tools/blinking.py).

A movie of immobilised UCNPs is reduced to one intensity-time trace per particle
and channel, and each trace is split into ON and OFF frames. The ON/OFF rule is
the one in the "Blinking analysis" methods of Mandal, Toll, Ma et al., Nat.
Nanotechnol. 21, 1297 (2026):

  * the threshold sits ``k`` (3 to 4) standard deviations above the mean of the
    trace's low-intensity distribution; a frame above it is ON;
  * for pure blinking that low level is the background; where a particle
    flickers without going dark, its lowest level is the OFF state;
  * duty cycle = fraction of the acquisition spent ON;
  * PPS = mean photons per second while ON.

Steps, in the order the tool runs them:

  projections()      one pass over the movie: mean image and a "peak" image
  register_mcl()     map the four MCL quadrants onto one another
  find_particles()   detections of every channel merged into one particle list
  photometry()       aperture sums minus a local background, for every frame
  analyze_traces()   OFF level, threshold, ON mask, events and per-trace metrics

Coordinates: ``x`` is the column and ``y`` the row. Positions are local to a
channel's region of the frame (``Region``) unless they are called global.
Intensities are photons per second (pps), converted from camera counts exactly
as the other PsyFit tools do (counts * 5 / gain / exposure / accumulations).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.signal import find_peaks
from scipy.spatial import cKDTree

MCL_CHANNELS = ("Blue", "Green", "Red", "NIR")
# Detection band of each MCL quadrant (dichroics at 510, 610 and 705 nm, 950 nm
# short-pass), for labels.
MCL_BANDS_NM = {"Blue": (400, 510), "Green": (510, 610), "Red": (610, 705), "NIR": (705, 950)}
NIKON_CHANNEL = "Localization"

OFF_AUTO = "Auto (paper rule)"
OFF_LOWEST = "Lowest level of each trace"
OFF_BACKGROUND = "Background"
OFF_MODES = (OFF_AUTO, OFF_LOWEST, OFF_BACKGROUND)

STATE_DARK = "dark"              # no ON events, nothing above background
STATE_BLINKING = "blinking"      # OFF level at background, ON events above it
STATE_FLICKERING = "flickering"  # OFF level above background, ON events above that
STATE_STEADY = "steady"          # above background throughout, no second level


# ---------------------------------------------------------------------------
# Movie
# ---------------------------------------------------------------------------
@dataclass
class Movie:
    frames: np.ndarray           # (T, H, W) camera counts; usually a memmap
    exposure_s: float
    cycle_s: float               # time between the starts of two frames
    gain: float
    accumulations: int
    path: str = ""

    @property
    def n_frames(self):
        return int(self.frames.shape[0])

    @property
    def shape(self):
        return tuple(int(v) for v in self.frames.shape[1:])

    @property
    def cps_factor(self):
        """Counts in one pixel of one frame -> photons per second."""
        return 5.0 / (self.gain or 1.0) / self.exposure_s / (self.accumulations or 1)


def open_movie(path):
    """Open a .sif without reading it: frames stay on disk until indexed."""
    import sif_parser
    try:
        data, meta = sif_parser.np_open(path, ignore_corrupt=True, lazy="memmap")
    except TypeError:                      # older sif_parser: no lazy reading
        data, meta = sif_parser.np_open(path, ignore_corrupt=True)
    if data.ndim == 2:
        data = data[None]
    exposure = float(meta.get("ExposureTime") or 1.0)
    cycle = float(meta.get("CycleTime") or 0.0)
    if not cycle > 0:
        cycle = exposure
    return Movie(frames=data, exposure_s=exposure, cycle_s=cycle,
                 gain=float(meta.get("GainDAC") or 1.0),
                 accumulations=int(meta.get("AccumulatedCycles") or 1), path=str(path))


def projections(frames, bin_frames=5, chunk=60, progress=None):
    """
    One pass over the movie.

    ``mean`` is the time average. ``peak`` is the brightest ``bin_frames``-frame
    average each pixel reaches, which shows particles that are ON too rarely to
    stand out of the mean. Both in camera counts.
    """
    T, H, W = frames.shape
    bin_frames = max(1, min(int(bin_frames), T))
    chunk = max(bin_frames, (int(chunk) // bin_frames) * bin_frames)
    total = np.zeros((H, W), dtype=np.float64)
    peak = np.full((H, W), -np.inf, dtype=np.float32)
    for t0 in range(0, T, chunk):
        blk = np.array(frames[t0:t0 + chunk], dtype=np.float32)
        total += blk.sum(axis=0, dtype=np.float64)
        n = (len(blk) // bin_frames) * bin_frames
        if n:
            np.maximum(peak, blk[:n].reshape(-1, bin_frames, H, W).mean(axis=1).max(axis=0),
                       out=peak)
        if progress:
            progress(min(t0 + chunk, T) / T)
    mean = (total / T).astype(np.float32)
    if not np.isfinite(peak).all():
        peak = mean.copy()
    return {"mean": mean, "peak": peak}


# ---------------------------------------------------------------------------
# Regions of the frame
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Region:
    name: str
    row0: int
    col0: int
    h: int
    w: int

    def crop(self, img):
        return img[..., self.row0:self.row0 + self.h, self.col0:self.col0 + self.w]


def mcl_regions(shape):
    """The four MCL quadrants (midpoint split), as mcl_merge.split_channels cuts them."""
    r, c = shape[0] // 2, shape[1] // 2
    return {"Blue": Region("Blue", r, 0, r, c), "Green": Region("Green", r, c, r, c),
            "Red": Region("Red", 0, 0, r, c), "NIR": Region("NIR", 0, c, r, c)}


def split(img, regions):
    return {name: reg.crop(img) for name, reg in regions.items()}


# ---------------------------------------------------------------------------
# Registration (MCL)
# ---------------------------------------------------------------------------
def register_mcl(reg_sources, movie_split, reference, channels, mode, refine=True):
    """
    Transforms carrying each channel's quadrant onto the reference quadrant.

    ``reg_sources`` are split registration images (a standard that emits in
    every channel); with none, or in the "auto" mode, the movie's own mean image
    is matched across channels instead. ``refine`` adds the movie's own small
    per-channel shift on top (the alignment drifts by about a pixel within a
    session). Returns ``(registrations, matrices)`` keyed by channel.
    """
    from tools import mcl_merge as mm
    channels = list(channels)
    use_image = mode == mm.REG_IMAGE and bool(reg_sources)
    sources = list(reg_sources) if use_image else [movie_split]
    regs = mm.register_channels(sources, reference, channels, mode,
                                aperture_sources=sources + [movie_split] if use_image else None)
    mats = {ch: np.asarray(regs[ch].matrix, dtype=float) for ch in channels}
    if refine and mode != mm.REG_NONE:
        ref_spots = mm.detect_spots(movie_split[reference])
        for ch in channels:
            if regs[ch].method in ("reference", "identity"):
                continue
            m, n = mm.refine_per_file(ref_spots, mm.detect_spots(movie_split[ch]), mats[ch])
            if n:
                shift = m[:2, 2] - mats[ch][:2, 2]
                regs[ch].note = "; ".join(filter(None, [
                    regs[ch].note, f"movie fine shift ({shift[0]:+.2f}, {shift[1]:+.2f}) px "
                                   f"from {n} particles"]))
                mats[ch] = m
    return regs, mats


def apply_matrix(m, pts):
    pts = np.asarray(pts, dtype=float).reshape(-1, 2)
    return pts @ m[:2, :2].T + m[:2, 2]


# ---------------------------------------------------------------------------
# Particles
# ---------------------------------------------------------------------------
@dataclass
class Particles:
    channels: tuple
    ref_xy: np.ndarray       # (N, 2) in the reference channel's region
    ch_xy: np.ndarray        # (N, C, 2) in each channel's own region
    detected: np.ndarray     # (N, C) seen by the spot finder in that channel

    def __len__(self):
        return int(len(self.ref_xy))

    def take(self, idx):
        return Particles(self.channels, self.ref_xy[idx], self.ch_xy[idx], self.detected[idx])


def _detect(img, k, min_distance, max_spots):
    from tools import mcl_merge as mm
    return mm.detect_spots(np.ascontiguousarray(img, dtype=np.float32), k=float(k),
                           min_distance=int(min_distance), max_spots=int(max_spots))


def find_particles(images, mats, channels, *, k=6.0, min_distance=4, merge_radius=2.5,
                   max_spots=600):
    """
    One particle list from the detections of every channel.

    ``images`` is a list of ``{channel: 2D image}`` (e.g. the mean and the peak
    projection); a channel's detections from all of them are pooled. A detection
    joins an existing particle when it maps to within ``merge_radius`` px of it
    in the reference frame, otherwise it starts a new one. Where a channel did
    not detect a particle, its position there comes from the registration.
    """
    channels = tuple(channels)
    inv = {ch: np.linalg.inv(mats[ch]) for ch in channels}
    ref_list, det_list = [], []          # det_list[i] = {channel: (x, y)}
    for ch in channels:
        spots = np.empty((0, 2))
        for img in images:
            new = _detect(img[ch], k, min_distance, max_spots)
            if len(spots) and len(new):
                new = new[cKDTree(spots).query(new)[0] > merge_radius]
            spots = np.vstack([spots, new])
        if not len(spots):
            continue
        mapped = apply_matrix(mats[ch], spots)
        ref_arr = np.array(ref_list).reshape(-1, 2)
        n_before = len(ref_arr)
        dist, idx = (cKDTree(ref_arr).query(mapped) if n_before
                     else (np.full(len(mapped), np.inf), np.zeros(len(mapped), int)))
        for p_ch, p_ref, d, j in zip(spots, mapped, dist, idx):
            if d <= merge_radius and ch not in det_list[j]:
                det_list[j][ch] = p_ch
            else:
                ref_list.append(p_ref)
                det_list.append({ch: p_ch})
        # A particle's reference position is the mean of its mapped detections.
        for j in range(len(ref_list)):
            pts = [apply_matrix(mats[c], det_list[j][c])[0] for c in det_list[j]]
            ref_list[j] = np.mean(pts, axis=0)
    n = len(ref_list)
    ref_xy = np.array(ref_list, dtype=float).reshape(n, 2)
    ch_xy = np.zeros((n, len(channels), 2))
    detected = np.zeros((n, len(channels)), dtype=bool)
    for i in range(n):
        for c, ch in enumerate(channels):
            if ch in det_list[i]:
                ch_xy[i, c] = det_list[i][ch]
                detected[i, c] = True
            else:
                ch_xy[i, c] = apply_matrix(inv[ch], ref_xy[i])[0]
    return Particles(channels, ref_xy, ch_xy, detected)


def global_centers(ch_xy, regions, channels):
    """Integer (row, col) on the full frame for positions ``(..., C, 2)``."""
    out = np.zeros(ch_xy.shape, dtype=np.int64)
    for c, ch in enumerate(channels):
        out[..., c, 0] = np.rint(ch_xy[..., c, 1]).astype(np.int64) + regions[ch].row0
        out[..., c, 1] = np.rint(ch_xy[..., c, 0]).astype(np.int64) + regions[ch].col0
    return out


def inside_all(ch_xy, regions, channels, margin):
    """Particles whose cut-out of half-width ``margin`` fits inside every channel's region."""
    ok = np.ones(ch_xy.shape[0], dtype=bool)
    for c, ch in enumerate(channels):
        x, y = np.rint(ch_xy[:, c, 0]), np.rint(ch_xy[:, c, 1])
        ok &= ((x >= margin) & (x <= regions[ch].w - 1 - margin)
               & (y >= margin) & (y <= regions[ch].h - 1 - margin))
    return ok


def nearest_neighbor(ref_xy):
    if len(ref_xy) < 2:
        return np.full(len(ref_xy), np.inf)
    return cKDTree(ref_xy).query(ref_xy, k=2)[0][:, 1]


# ---------------------------------------------------------------------------
# Aperture photometry
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Aperture:
    r_ap: float = 3.0     # signal: pixels within this radius
    r_in: float = 5.0     # background: annulus between r_in and r_out
    r_out: float = 8.0

    @property
    def half(self):
        return int(np.ceil(self.r_out))

    def offsets(self):
        yy, xx = np.mgrid[-self.half:self.half + 1, -self.half:self.half + 1]
        rr = np.hypot(yy, xx)
        ap, ann = rr <= self.r_ap, (rr >= self.r_in) & (rr <= self.r_out)
        return (yy[ap], xx[ap]), (yy[ann], xx[ann])


def annulus_weights(mean_img, centers_rc, ann_off, spots_rc, r_excl):
    """
    Which annulus pixels to average for the background, per aperture: 1 or 0.

    Pixels near another detection are left out, and so are pixels that stand
    above the rest of the annulus in the mean image (an undetected neighbour).
    The mask is fixed in time so the background of every frame is a plain mean
    of the same pixels: a median would sit below the mean of the camera's
    skewed noise and leave a positive offset on every trace.
    """
    dy, dx = ann_off
    centers_rc = np.asarray(centers_rc).reshape(-1, 2)
    w = np.ones((len(centers_rc), len(dy)), dtype=np.float32)
    H, W = mean_img.shape
    tree = cKDTree(spots_rc) if len(spots_rc) else None
    reach = float(np.hypot(dy, dx).max()) + r_excl
    for i, (r, c) in enumerate(centers_rc):
        rows, cols = r + dy, c + dx
        keep = np.ones(len(dy), dtype=bool)
        if tree is not None:
            for j in tree.query_ball_point([r, c], reach):
                sr, sc = spots_rc[j]
                if np.hypot(sr - r, sc - c) < 2.0:      # the particle itself
                    continue
                keep &= np.hypot(rows - sr, cols - sc) >= r_excl
        vals = mean_img[np.clip(rows, 0, H - 1), np.clip(cols, 0, W - 1)]
        if keep.sum() >= 8:
            med = np.median(vals[keep])
            mad = 1.4826 * np.median(np.abs(vals[keep] - med))
            keep &= vals <= med + 3.0 * max(mad, 1e-6)
        if keep.sum() >= max(8, 0.3 * len(dy)):
            w[i] = keep
    return w


def extract_traces(frames, centers_rc, aperture, weights=None, progress=None):
    """
    Background-subtracted aperture sum in every frame, in camera counts.

    ``centers_rc`` is ``(M, 2)`` integer global (row, col). Returns ``(flux, bg)``,
    each ``(M, T)``: ``flux`` is the sum over the aperture of (pixel - local
    background) and ``bg`` that background per pixel.
    """
    centers_rc = np.asarray(centers_rc, dtype=np.int64).reshape(-1, 2)
    (dy_ap, dx_ap), (dy_an, dx_an) = aperture.offsets()
    M, T = len(centers_rc), int(frames.shape[0])
    flux = np.zeros((M, T), dtype=np.float32)
    bg = np.zeros((M, T), dtype=np.float32)
    if M == 0:
        return flux, bg
    rows_ap, cols_ap = centers_rc[:, :1] + dy_ap[None], centers_rc[:, 1:] + dx_ap[None]
    rows_an, cols_an = centers_rc[:, :1] + dy_an[None], centers_rc[:, 1:] + dx_an[None]
    w = np.ones(rows_an.shape, dtype=np.float32) if weights is None else weights
    wsum = w.sum(axis=1)
    chunk = int(np.clip(3e7 // max(1, M * len(dy_an)), 4, 120))
    for t0 in range(0, T, chunk):
        blk = np.array(frames[t0:t0 + chunk], dtype=np.float32)
        b = (blk[:, rows_an, cols_an] * w).sum(axis=2) / wsum
        f = blk[:, rows_ap, cols_ap].sum(axis=2) - len(dy_ap) * b
        flux[:, t0:t0 + len(blk)] = f.T
        bg[:, t0:t0 + len(blk)] = b.T
        if progress:
            progress(min(t0 + chunk, T) / T)
    return flux, bg


def blank_positions(region_shape, spots_xy, n, min_dist, margin, seed=0):
    """Random positions at least ``min_dist`` px from every detection, inside the
    box the detections span (the illuminated field)."""
    h, w = region_shape
    spots_xy = np.asarray(spots_xy, dtype=float).reshape(-1, 2)
    if len(spots_xy) >= 4:
        x0, y0 = np.maximum(spots_xy.min(axis=0), margin)
        x1, y1 = np.minimum(spots_xy.max(axis=0), [w - 1 - margin, h - 1 - margin])
    else:
        x0, y0, x1, y1 = margin, margin, w - 1 - margin, h - 1 - margin
    if x1 <= x0 or y1 <= y0:
        return np.empty((0, 2))
    rng = np.random.default_rng(seed)
    cand = np.column_stack([rng.uniform(x0, x1, 40 * n), rng.uniform(y0, y1, 40 * n)])
    if len(spots_xy):
        cand = cand[cKDTree(spots_xy).query(cand)[0] >= min_dist]
    out = []
    for p in cand:                       # keep blanks apart from one another too
        if all(np.hypot(*(p - q)) >= min_dist for q in out):
            out.append(p)
            if len(out) == n:
                break
    return np.array(out).reshape(-1, 2)


def aperture_fraction(mean_img, spots_xy, r_ap, r_total=6.0, r_bg=(7.0, 9.5), isolation=14.0,
                      max_n=40):
    """
    Share of a particle's light that falls inside ``r_ap``, measured on the mean
    image of isolated particles (light within ``r_total`` px counted as all of
    it). Returns ``(fraction, n_particles)``; ``(nan, 0)`` when none qualify.
    """
    spots_xy = np.asarray(spots_xy, dtype=float).reshape(-1, 2)
    if len(spots_xy) == 0:
        return float("nan"), 0
    half = int(np.ceil(r_bg[1]))
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1]
    rr = np.hypot(yy, xx)
    nn = nearest_neighbor(spots_xy)
    h, w = mean_img.shape
    rows = []
    for (x, y), d in zip(spots_xy, nn):
        r, c = int(round(y)), int(round(x))
        if d < isolation or not (half <= r < h - half and half <= c < w - half):
            continue
        cut = mean_img[r - half:r + half + 1, c - half:c + half + 1].astype(float)
        ring = cut[(rr >= r_bg[0]) & (rr <= r_bg[1])]
        cut = cut - np.median(ring)
        tot = cut[rr <= r_total].sum()
        noise = 1.4826 * np.median(np.abs(ring - np.median(ring))) * np.sqrt((rr <= r_total).sum())
        if tot > 10 * max(noise, 1e-9):
            rows.append((tot, cut[rr <= r_ap].sum() / tot))
    if len(rows) < 3:
        return float("nan"), len(rows)
    rows.sort(reverse=True)
    frac = float(np.median([f for _, f in rows[:max_n]]))
    return float(np.clip(frac, 0.3, 1.0)), min(len(rows), max_n)


def photometry(frames, particles, regions, mean_img, aperture, cps_factor, *, n_blank=40,
               correct_aperture=True, progress=None):
    """
    Traces of every particle in every channel, plus particle-free "blank"
    apertures in each channel that give the background trace and its noise.

    Returns a dict:
      ``traces``      (N, C, T) pps, background-subtracted
      ``blank``       (C, B, T) pps, the same measurement on empty positions
      ``blank_xy``    (C, B, 2) where those are (channel region coordinates)
      ``ap_fraction`` (C,) share of the light inside the aperture (traces are
                      already divided by it when ``correct_aperture``)
      ``ap_n``        (C,) particles that share was measured on
    """
    channels = particles.channels
    C, N, T = len(channels), len(particles), int(frames.shape[0])
    margin = aperture.half + 1
    (_, _), ann_off = aperture.offsets()
    centers = global_centers(particles.ch_xy, regions, channels)          # (N, C, 2)

    blanks_xy = []
    for c, ch in enumerate(channels):
        reg = regions[ch]
        blanks_xy.append(blank_positions(
            (reg.h, reg.w), particles.ch_xy[:, c], n_blank,
            min_dist=aperture.r_out + aperture.r_ap + 2, margin=margin, seed=c))
    B = min((len(b) for b in blanks_xy), default=0)
    blank_xy = np.zeros((C, B, 2))
    for c in range(C):
        blank_xy[c] = blanks_xy[c][:B]
    blank_centers = np.zeros((C, B, 2), dtype=np.int64)
    for c, ch in enumerate(channels):
        blank_centers[c, :, 0] = np.rint(blank_xy[c, :, 1]).astype(np.int64) + regions[ch].row0
        blank_centers[c, :, 1] = np.rint(blank_xy[c, :, 0]).astype(np.int64) + regions[ch].col0

    all_centers = np.concatenate([centers.reshape(-1, 2), blank_centers.reshape(-1, 2)])
    spots_rc = centers.reshape(-1, 2).astype(float)
    weights = annulus_weights(mean_img, all_centers, ann_off, spots_rc, r_excl=aperture.r_ap + 1.5)
    flux, _ = extract_traces(frames, all_centers, aperture, weights, progress)
    flux *= cps_factor
    traces = flux[:N * C].reshape(N, C, T)
    blank = flux[N * C:].reshape(C, B, T)

    ap_fraction, ap_n = np.ones(C), np.zeros(C, dtype=int)
    for c, ch in enumerate(channels):
        frac, n = aperture_fraction(regions[ch].crop(mean_img), particles.ch_xy[:, c],
                                    aperture.r_ap)
        if not np.isfinite(frac):       # too few isolated particles: Gaussian PSF, sigma 1.5 px
            frac = 1.0 - np.exp(-aperture.r_ap ** 2 / (2 * 1.5 ** 2))
        ap_fraction[c], ap_n[c] = frac, n
    if correct_aperture:
        traces = traces / ap_fraction[None, :, None].astype(np.float32)
        blank = blank / ap_fraction[:, None, None].astype(np.float32)
    return {"traces": traces.astype(np.float32), "blank": blank.astype(np.float32),
            "blank_xy": blank_xy, "ap_fraction": ap_fraction, "ap_n": ap_n}


# ---------------------------------------------------------------------------
# ON / OFF
# ---------------------------------------------------------------------------
def _half_rms(x, level):
    """Spread of a level from the points at or below it. The low side of a
    trace holds no ON frames and none of the camera's high-side noise tail."""
    low = x[x <= level]
    if len(low) < 3:
        return float("nan")
    return float(np.sqrt(np.mean((low - level) ** 2)))


def diff_sigma(x):
    """Noise within a level, from frame-to-frame differences (switches are too
    rare to move the median)."""
    d = np.diff(x)
    if len(d) < 2:
        return 0.0
    return float(1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2.0))


def lowest_state(x, min_frames=6, valley=0.5, smooth=5):
    """
    Mean and standard deviation of a trace's lowest intensity level.

    Levels are told apart on a running median of the trace (``smooth`` frames):
    a level a particle stays in for a few frames keeps its value there while the
    frame-to-frame noise shrinks, so a quiet OFF level separates from a noisy ON
    level that the raw intensities would blur into it. The histogram of that
    smoothed trace is itself smoothed by the remaining noise; its lowest mode is
    cut from the next one where the density between them falls to ``valley`` of
    the smaller peak or less (so ripples on one broad level do not split it),
    and has to hold ``min_frames`` frames to count.

    The frames that belong to the lowest mode then give the level from their
    raw intensities: the median, with the spread taken from the points below it
    and points more than 3 sigma above clipped, to convergence.

    Returns ``(level, sigma, n_frames_in_level)``.
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 8:
        return (float(np.median(x)) if len(x) else float("nan"),
                float(np.std(x)) if len(x) else float("nan"), len(x))
    sd = diff_sigma(x)
    if not sd > 0:
        sd = float(np.std(x)) or 1.0
    if smooth > 1 and len(x) >= 4 * smooth:
        xs = ndimage.median_filter(x, size=int(smooth), mode="nearest")
        # Half the noise left on a running median: the smoothed trace has
        # already spread each level by that much, and a full-width kernel on
        # top would close the gap between a quiet OFF and a noisy ON level.
        bw = 0.5 * sd * 1.2533 / np.sqrt(smooth)
    else:
        xs, bw = x, sd
    lo, hi = float(xs.min()), float(xs.max())
    step = max(bw / 4.0, (hi - lo) / 4000.0, 1e-12)
    nb = int(np.ceil((hi - lo) / step)) + 9
    edges = lo - 4 * step + step * np.arange(nb + 1)
    hist = np.histogram(xs, bins=edges)[0].astype(float)
    dens = ndimage.gaussian_filter1d(hist, bw / step, mode="constant")
    peaks = find_peaks(np.concatenate([[0.0], dens, [0.0]]))[0] - 1

    start, upper = 0, np.inf            # bins [start, ...] and the value bound above
    if len(peaks) > 1:
        cur = peaks[0]
        for p in peaks[1:]:
            v = cur + int(np.argmin(dens[cur:p + 1]))
            if dens[v] <= valley * min(dens[cur], dens[p]):
                if hist[start:v + 1].sum() >= min_frames:
                    upper = edges[v + 1]
                    break
                start, cur = v + 1, p         # a few stray low points: not a level
            elif dens[p] > dens[cur]:
                cur = p
    sel = x[(xs >= edges[start]) & (xs <= upper)]
    if len(sel) < 3:
        sel = x
    level, sigma, kept = float(np.median(sel)), sd, sel
    for _ in range(12):
        s = _half_rms(kept, level)
        sigma = s if np.isfinite(s) and s > 0 else sd
        kept = sel[sel <= level + 3.0 * sigma]
        new = float(np.median(kept))
        if abs(new - level) < 0.01 * sigma:
            level = new
            break
        level = new
    s = _half_rms(kept, level)
    sigma = s if np.isfinite(s) and s > 0 else sd
    return level, float(sigma), int(len(kept))


def drop_weak_single_frames(x, mask, strong_level):
    """Clear ON runs one frame long unless that frame is above ``strong_level``."""
    if not np.isfinite(strong_level) and strong_level < 0:
        return mask
    starts, lengths = runs(mask)
    out = mask.copy()
    for s in starts[lengths == 1]:
        if not x[s] > strong_level:
            out[s] = False
    return out


def runs(mask):
    """Start index and length of each run of True in a 1D boolean array."""
    m = np.concatenate([[False], np.asarray(mask, dtype=bool), [False]])
    d = np.diff(m.astype(np.int8))
    starts = np.flatnonzero(d == 1)
    return starts, np.flatnonzero(d == -1) - starts


SPIKES_STRONG = "Keep only strong ones"
SPIKES_ALL = "Keep all (frame by frame, as in the paper)"
SPIKES_NONE = "Drop all (ON events last 2+ frames)"
SPIKE_RULES = (SPIKES_STRONG, SPIKES_ALL, SPIKES_NONE)
# A lone ON frame counts when it clears the OFF level by this many times the
# threshold margin. The camera's noise has a long high-side tail: on blank
# apertures 1.2% of frames sit above a 3.5 sigma threshold (a Gaussian would put
# 0.02% there), nearly all of them alone, and 0.01% above twice that margin.
STRONG_SPIKE_FACTOR = 2.0


def _spike_level(rule, level, sigma, k):
    if rule == SPIKES_ALL:
        return -np.inf
    if rule == SPIKES_NONE:
        return np.inf
    return level + STRONG_SPIKE_FACTOR * k * sigma


def classify(x, *, k=3.5, sigma_bg=np.nan, mode=OFF_AUTO, spikes=SPIKES_STRONG,
             false_on_rate=0.0):
    """
    Split one trace into ON and OFF frames.

    The OFF state is the trace's lowest level and the threshold sits ``k`` of
    its standard deviations above its mean. One case is treated differently, as
    in the paper: a particle that is above background the whole time and shows
    no second level (non-blinking) has the background as its OFF state, so it
    comes out ON throughout rather than OFF throughout.

    ``spikes`` says what to do with ON runs a single frame long, which is what
    camera noise produces (see ``STRONG_SPIKE_FACTOR``).

    A second level is taken to be there when more frames are ON than the noise
    alone leaves (``false_on_rate``, measured on blank apertures with the same
    rule, plus three standard deviations of that count; never fewer than three
    frames), or when at least three frames clear three times the margin.

    Returns a dict with ``on`` (bool per frame), ``off_level``, ``off_sigma``,
    ``threshold``, ``state`` and ``off_reference`` ("lowest level" or
    "background").
    """
    x = np.asarray(x, dtype=float)
    level, sigma, _ = lowest_state(x)
    if not np.isfinite(sigma_bg) or sigma_bg <= 0:
        sigma_bg = sigma
    thr_low, thr_bg = level + k * sigma, k * sigma_bg
    above = drop_weak_single_frames(x, x > thr_low, _spike_level(spikes, level, sigma, k))
    expected = false_on_rate * len(x)
    second_level = bool(above.sum() >= max(3.0, expected + 3.0 * np.sqrt(expected) + 1.0)
                        or (x > level + 3.0 * k * sigma).sum() >= 3)
    floor_above_bg = bool(level > thr_bg)

    use_background = floor_above_bg and (
        mode == OFF_BACKGROUND or (mode == OFF_AUTO and not second_level))
    if use_background:
        threshold, off_level, off_sigma, ref = thr_bg, 0.0, sigma_bg, "background"
        on = drop_weak_single_frames(x, x > threshold, _spike_level(spikes, 0.0, sigma_bg, k))
    else:
        threshold, off_level, off_sigma, ref = thr_low, level, sigma, "lowest level"
        on = above

    if floor_above_bg:
        state = STATE_FLICKERING if second_level else STATE_STEADY
    else:
        state = STATE_BLINKING if second_level else STATE_DARK
    return {"on": on, "off_level": float(off_level), "off_sigma": float(off_sigma),
            "threshold": float(threshold), "state": state, "off_reference": ref,
            "lowest_level": float(level), "lowest_sigma": float(sigma)}


def background_noise(blank, k=3.5, spikes=SPIKES_STRONG):
    """
    Noise of the measurement from blank-aperture traces ``(B, T)``.

    Returns ``(sigma, false_on_rate)``: the typical standard deviation of a
    blank trace, and the fraction of blank frames the ON rule calls ON with
    these settings, which is the floor under any duty cycle.
    """
    blank = np.asarray(blank, dtype=float).reshape(-1, blank.shape[-1])
    if len(blank) == 0:
        return float("nan"), 0.0
    sig, rate, mean = [], [], []
    for tr in blank:
        level, s, _ = lowest_state(tr)
        sig.append(s)
        on = drop_weak_single_frames(tr, tr > level + k * s, _spike_level(spikes, level, s, k))
        rate.append(on.mean())
        mean.append(np.mean(tr))
    mean = np.array(mean)
    # A blank that sits on an undetected dim particle is not a blank.
    mad = 1.4826 * np.median(np.abs(mean - np.median(mean))) or 1e-9
    ok = mean <= np.median(mean) + 4.0 * mad
    return float(np.median(np.array(sig)[ok])), float(np.mean(np.array(rate)[ok]))


def trace_metrics(x, on, off_level, cycle_s, exposure_s):
    """Numbers for one trace given its ON mask. Brightness in pps is above the
    local background; ``*_above_off`` is above the OFF level instead."""
    x = np.asarray(x, dtype=float)
    T = len(x)
    starts, lengths = runs(on)
    off_starts, off_lengths = runs(~on)
    # Runs cut by the start or end of the movie are shorter than the real dwell.
    whole = (starts > 0) & (starts + lengths < T)
    off_whole = (off_starts > 0) & (off_starts + off_lengths < T)
    n_on = int(on.sum())
    photons_ev = np.array([x[s:s + n].sum() for s, n in zip(starts, lengths)]) * exposure_s
    return {
        "duty_cycle": n_on / T if T else np.nan,
        "n_events": int(len(starts)),
        "on_pps": float(x[on].mean()) if n_on else np.nan,
        "on_pps_above_off": float(x[on].mean() - off_level) if n_on else np.nan,
        "off_pps": float(x[~on].mean()) if n_on < T else np.nan,
        "mean_pps": float(x.mean()) if T else np.nan,
        "total_photons": float(x.sum() * exposure_s),
        "photons_per_event": float(photons_ev.mean()) if len(photons_ev) else np.nan,
        "peak_pps": float(x.max()) if T else np.nan,
        "on_dwell_s": float(lengths[whole].mean() * cycle_s) if whole.any() else np.nan,
        "off_dwell_s": float(off_lengths[off_whole].mean() * cycle_s) if off_whole.any() else np.nan,
    }


def event_rows(x, on, off_level, cycle_s, exposure_s):
    """One dict per ON event (spike) of a trace."""
    x = np.asarray(x, dtype=float)
    T = len(x)
    out = []
    for i, (s, n) in enumerate(zip(*runs(on))):
        seg = x[s:s + n]
        out.append({
            "event": i + 1, "start_frame": int(s) + 1, "start_s": s * cycle_s,
            "duration_frames": int(n), "duration_s": n * cycle_s,
            "mean_pps": float(seg.mean()), "peak_pps": float(seg.max()),
            "photons": float(seg.sum() * exposure_s),
            "photons_above_off": float((seg - off_level).sum() * exposure_s),
            "cut_by_movie_edge": bool(s == 0 or s + n == T),
        })
    return out


def analyze_traces(traces, blank, channels, *, k=3.5, mode=OFF_AUTO, spikes=SPIKES_STRONG,
                   cycle_s=1.0, exposure_s=1.0):
    """
    ON/OFF analysis of every trace.

    ``traces`` is ``(N, C, T)`` pps and ``blank`` ``(C, B, T)``. Returns a dict:
      ``on``        (N, C, T) bool
      ``summary``   one row per particle and channel
      ``events``    one row per ON event
      ``noise``     one row per channel: background sigma and false-ON rate
    """
    N, C, T = traces.shape
    on = np.zeros((N, C, T), dtype=bool)
    sigma_bg, fp = np.full(C, np.nan), np.zeros(C)
    for c in range(C):
        if blank.shape[1]:
            sigma_bg[c], fp[c] = background_noise(blank[c], k, spikes)
    rows, events = [], []
    for i in range(N):
        for c, ch in enumerate(channels):
            x = traces[i, c]
            res = classify(x, k=k, sigma_bg=sigma_bg[c], mode=mode, spikes=spikes,
                           false_on_rate=fp[c])
            on[i, c] = res["on"]
            m = trace_metrics(x, res["on"], res["off_level"], cycle_s, exposure_s)
            rows.append({"particle": i, "channel": ch, "state": res["state"], **m,
                         "off_level_pps": res["off_level"], "off_sigma_pps": res["off_sigma"],
                         "threshold_pps": res["threshold"], "off_reference": res["off_reference"],
                         "lowest_level_pps": res["lowest_level"]})
            for ev in event_rows(x, res["on"], res["off_level"], cycle_s, exposure_s):
                events.append({"particle": i, "channel": ch, **ev})
    noise = pd.DataFrame({"channel": list(channels), "background_sigma_pps": sigma_bg,
                          "false_on_rate": fp})
    event_cols = ["particle", "channel", "event", "start_frame", "start_s", "duration_frames",
                  "duration_s", "mean_pps", "peak_pps", "photons", "photons_above_off",
                  "cut_by_movie_edge"]
    return {"on": on, "summary": pd.DataFrame(rows),
            "events": pd.DataFrame(events, columns=event_cols), "noise": noise}


def emitting(summary, noise, n_particles, min_mean_sigma=0.5):
    """
    Which detections are particles at all: True where at least one channel
    shows ON events or steady light, or a time-averaged brightness of at least
    ``min_mean_sigma`` single-frame noise sigmas. A noise peak picked up by the
    spot finder fails all three and would otherwise count as a particle with a
    duty cycle of zero.
    """
    keep = np.zeros(n_particles, dtype=bool)
    if summary.empty:
        return keep
    sig = dict(zip(noise["channel"], noise["background_sigma_pps"]))
    s = summary.assign(_sig=summary["channel"].map(sig))
    ok = (s["state"] != STATE_DARK) | (s["mean_pps"] > min_mean_sigma * s["_sig"])
    keep[s.loc[ok, "particle"].unique()] = True
    return keep


# ---------------------------------------------------------------------------
# Across channels and over time
# ---------------------------------------------------------------------------
def coincidence(on):
    """``M[a, b]`` = of the frames channel a is ON, the fraction channel b is ON
    too, pooled over particles ``(N, C, T)``. NaN where a is never ON."""
    C = on.shape[1]
    m = np.full((C, C), np.nan)
    flat = on.transpose(1, 0, 2).reshape(C, -1)
    for a in range(C):
        na = flat[a].sum()
        if na:
            for b in range(C):
                m[a, b] = (flat[a] & flat[b]).sum() / na
    return m


def channel_correlation(traces):
    """Median over particles of the Pearson correlation between two channels' traces."""
    N, C, _ = traces.shape
    out = np.full((C, C), np.nan)
    if N == 0:
        return out
    x = traces - traces.mean(axis=2, keepdims=True)
    sd = np.sqrt((x ** 2).sum(axis=2))
    sd[sd == 0] = np.nan
    for a in range(C):
        for b in range(C):
            r = (x[:, a] * x[:, b]).sum(axis=1) / (sd[:, a] * sd[:, b])
            if np.isfinite(r).any():
                out[a, b] = np.nanmedian(r)
    return out


def over_time(traces, on):
    """
    Ensemble behaviour through the movie, per channel (the paper's check for
    photobleaching and statistical aging). Returns ``(C, T)`` arrays:
    ``fraction_on``, ``intensity`` (summed over particles, divided by its time
    mean) and ``cumulative_cycles`` (mean OFF-to-ON switches so far) with its
    standard error ``cumulative_sem``.
    """
    N, C, T = traces.shape
    if N == 0:
        z = np.zeros((C, T))
        return {"fraction_on": z, "intensity": z.copy(), "cumulative_cycles": z.copy(),
                "cumulative_sem": z.copy()}
    total = traces.sum(axis=0)
    norm = total.mean(axis=1, keepdims=True)
    norm[norm == 0] = np.nan
    rise = np.zeros((N, C, T))
    rise[:, :, 1:] = on[:, :, 1:] & ~on[:, :, :-1]
    rise[:, :, 0] = on[:, :, 0]
    cum = np.cumsum(rise, axis=2)
    return {"fraction_on": on.mean(axis=0), "intensity": total / norm,
            "cumulative_cycles": cum.mean(axis=0),
            "cumulative_sem": cum.std(axis=0) / np.sqrt(N)}


def channel_summary(summary, noise, channels):
    """Per-channel means over particles, as in the paper's bar and point plots."""
    rows = []
    for ch in channels:
        s = summary[summary["channel"] == ch]
        nz = noise[noise["channel"] == ch]
        emitting = s[s["state"] != STATE_DARK]
        rows.append({
            "channel": ch,
            "particles": int(len(s)),
            "with ON events": int((s["n_events"] > 0).sum()),
            "duty cycle (mean)": s["duty_cycle"].mean(),
            "duty cycle (SD)": s["duty_cycle"].std(),
            "duty cycle (median)": s["duty_cycle"].median(),
            "PPS while ON (mean)": s["on_pps"].mean(),
            "PPS while ON (SD)": s["on_pps"].std(),
            "time-avg brightness (pps)": s["mean_pps"].mean(),
            "photons per event": s["photons_per_event"].mean(),
            "ON dwell (s)": s["on_dwell_s"].mean(),
            "OFF dwell (s)": s["off_dwell_s"].mean(),
            "events per particle": s["n_events"].mean(),
            "not dark": int(len(emitting)),
            "false-ON rate (blank)": float(nz["false_on_rate"].iloc[0]) if len(nz) else np.nan,
            "background sigma (pps)": float(nz["background_sigma_pps"].iloc[0]) if len(nz) else np.nan,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Nikon: the spectrally dispersed copy
# ---------------------------------------------------------------------------
SPEC_LEFT, SPEC_RIGHT, SPEC_NPTS = 90, 9, 100      # as tools/get_spectra.py samples it


def spectral_geometry(xy, calibration, calib_fits):
    """
    Where a particle's spectrum lands and its wavelength axis.

    ``xy`` is the particle on the displayed (vertically flipped) frame, the
    coordinates the calibration grid is in. Returns ``(xs, ys, wavelengths)``:
    the spectrum is sampled at ``SPEC_NPTS`` columns from ``xs - SPEC_LEFT`` to
    ``xs + SPEC_RIGHT`` on row ``ys``, exactly as Get Spectra does.
    """
    import utils
    keys = list(calibration.keys())
    grid = np.array([calibration[key][1] for key in keys], dtype=float)
    grid_images = np.array([calibration[key][3] for key in keys], dtype=float)
    _, image = utils.get_image(np.array(xy, dtype=float), grid, grid_images)
    xs, ys = float(image[0]), float(image[1])
    order = np.argsort(np.hypot(grid[:, 0] - xy[0], grid[:, 1] - xy[1]))
    closest = next((keys[j] for j in order if keys[j] in calib_fits), None)
    if closest is None:
        raise ValueError("no wavelength fit near this particle in the calibration")
    wavelengths = utils.exp(np.arange(SPEC_NPTS), *calib_fits[closest])
    return xs, ys, np.asarray(wavelengths, dtype=float)


def extract_spectra(frames, xs, ys, *, half_rows=2, bg_rows=(5, 9), progress=None):
    """
    A particle's spectrum in every frame, averaged over ``2 * half_rows + 1``
    rows (5 by default), in camera counts per pixel.

    ``frames`` is the displayed (flipped) movie. The background under the
    spectrum comes from the rows ``bg_rows`` above and below it: its shape along
    the spectrum is the time median of those rows (the glow does not blink) and
    each frame adds one offset, the camera baseline of that frame. Returns
    ``(spectra, strip)``: ``(T, SPEC_NPTS)`` and the mean raw strip around the
    spectrum ``(2 * bg_rows[1] + 1, SPEC_NPTS)`` for display.
    """
    T, H, W = frames.shape
    ry = int(round(ys))
    if not (half_rows <= ry < H - half_rows):
        raise ValueError("the spectrum falls off the top or bottom of the frame")
    xq = np.linspace(xs - SPEC_LEFT, xs + SPEC_RIGHT, SPEC_NPTS)
    x0 = np.clip(np.floor(xq).astype(int), 0, W - 2)
    frac = np.clip(xq - x0, 0.0, 1.0).astype(np.float32)
    off = bg_rows[1]
    rows = np.arange(ry - off, ry + off + 1)
    valid = (rows >= 0) & (rows < H)
    rel = rows - ry
    sig_sel = valid & (np.abs(rel) <= half_rows)
    bg_sel = valid & (np.abs(rel) >= bg_rows[0])

    spectra = np.zeros((T, SPEC_NPTS), dtype=np.float32)
    bg = np.zeros((T, SPEC_NPTS), dtype=np.float32)
    strip_sum = np.zeros((len(rows), SPEC_NPTS), dtype=np.float64)
    c0, c1 = int(x0.min()), int(x0.max()) + 2
    chunk = 200
    for t0 in range(0, T, chunk):
        blk = np.array(frames[t0:t0 + chunk, max(rows[0], 0):min(rows[-1], H - 1) + 1, c0:c1],
                       dtype=np.float32)
        full = np.zeros((len(blk), len(rows), c1 - c0), dtype=np.float32)
        full[:, valid] = blk
        samp = full[:, :, x0 - c0] * (1 - frac) + full[:, :, x0 - c0 + 1] * frac   # (t, rows, 100)
        spectra[t0:t0 + len(blk)] = samp[:, sig_sel].mean(axis=1)
        if bg_sel.any():
            bg[t0:t0 + len(blk)] = np.median(samp[:, bg_sel], axis=1)
        strip_sum += samp.sum(axis=0)
        if progress:
            progress(min(t0 + chunk, T) / T)
    if bg_sel.any():
        shape = np.median(bg, axis=0)
        offset = np.median(bg - shape[None], axis=1)
        spectra = spectra - (shape[None] + offset[:, None])
    else:
        spectra = spectra - np.median(spectra, axis=1, keepdims=True)
    return spectra, (strip_sum / T).astype(np.float32)


def band_traces(spectra, wavelengths, bands):
    """Sum of each spectrum over wavelength bands ``{name: (lo, hi)}`` -> ``(n_bands, T)``."""
    out = np.zeros((len(bands), spectra.shape[0]), dtype=np.float32)
    for i, (lo, hi) in enumerate(bands.values()):
        sel = (wavelengths >= lo) & (wavelengths < hi)
        if sel.any():
            out[i] = spectra[:, sel].sum(axis=1)
    return out
