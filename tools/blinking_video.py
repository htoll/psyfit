"""
Videos for the Blinking tool.

Three renderers, each a generator of RGB frames:

  merged_video()    the registered MCL channels overlaid as one colour image
  psf_video()       one particle: its channels side by side, each in its own
                    colour, above the intensity traces with a time cursor
  spectrum_video()  one particle on the Nikon: its image, its dispersed streak
                    and that frame's spectrum, above the intensity trace

Frames are put together with numpy and PIL. Anything that needs real plotting
(traces, the spectrum axes) is drawn once with matplotlib and only the moving
parts are painted per frame, which keeps a 600-frame video to a few seconds.
"""
from __future__ import annotations

import functools
import os
import tempfile

import matplotlib
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure
from matplotlib.ticker import EngFormatter, MaxNLocator
from PIL import Image, ImageDraw, ImageFont

INK = (255, 255, 255)
INK_DIM = (150, 150, 150)
OFF_FRAME = (70, 70, 70)
_FONT_PATH = os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "DejaVuSans.ttf")
_FONT_BOLD = os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "DejaVuSans-Bold.ttf")


@functools.lru_cache(maxsize=32)
def _font(size, bold=False):
    try:
        return ImageFont.truetype(_FONT_BOLD if bold else _FONT_PATH, int(size))
    except OSError:
        return ImageFont.load_default()


def _rgb255(color):
    return tuple(int(round(255 * v)) for v in to_rgb(color))


def _even(frame):
    h, w = frame.shape[:2]
    return frame[:h - h % 2, :w - w % 2]


def encode_mp4(frames, fps, n_frames=None, progress=None, quality=7):
    """H.264 .mp4 bytes from an iterable of RGB uint8 frames (all one size).
    ``quality`` is imageio's 0-10 scale; camera noise compresses badly, so a
    full-field video wants about 6 to stay a reasonable size."""
    import imageio
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    tmp.close()
    try:
        writer = imageio.get_writer(tmp.name, fps=float(fps), codec="libx264",
                                    pixelformat="yuv420p", quality=quality,
                                    format="FFMPEG", macro_block_size=1)
        try:
            for i, frame in enumerate(frames):
                writer.append_data(np.ascontiguousarray(_even(frame)))
                if progress and n_frames:
                    progress(min((i + 1) / n_frames, 1.0))
        finally:
            writer.close()
        with open(tmp.name, "rb") as fh:
            return fh.read()
    finally:
        try:
            os.remove(tmp.name)
        except OSError:
            pass


def frame_indices(n_total, f0=0, f1=None, step=1):
    f1 = n_total if f1 is None else min(int(f1), n_total)
    return list(range(max(int(f0), 0), f1, max(int(step), 1)))


def wavelength_to_rgb(nm):
    """Approximate display colour of a wavelength; dim grey-red past the visible."""
    nm = float(nm)
    if nm < 380:
        return (0.35, 0.0, 0.45)
    if nm < 440:
        r, g, b = -(nm - 440) / 60.0, 0.0, 1.0
    elif nm < 490:
        r, g, b = 0.0, (nm - 440) / 50.0, 1.0
    elif nm < 510:
        r, g, b = 0.0, 1.0, -(nm - 510) / 20.0
    elif nm < 580:
        r, g, b = (nm - 510) / 70.0, 1.0, 0.0
    elif nm < 645:
        r, g, b = 1.0, -(nm - 645) / 65.0, 0.0
    elif nm <= 750:
        r, g, b = 1.0, 0.0, 0.0
    else:
        return (0.45, 0.22, 0.26)
    fade = 0.3 + 0.7 * (nm - 380) / 40.0 if nm < 420 else (
        0.3 + 0.7 * (750 - nm) / 50.0 if nm > 700 else 1.0)
    return (r * fade, g * fade, b * fade)


# ---------------------------------------------------------------------------
# A matplotlib plot drawn once, with the pixel positions of its data
# ---------------------------------------------------------------------------
class StaticPlot:
    def __init__(self, fig, axes):
        fig.canvas.draw()
        self.img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
        self.h, self.w = self.img.shape[:2]
        self._tf = [ax.transData for ax in axes]
        self.boxes = []                      # (left, top, right, bottom) pixel box per axes
        for ax in axes:
            bb = ax.get_window_extent()
            self.boxes.append((int(round(bb.x0)), int(round(self.h - bb.y1)),
                               int(round(bb.x1)), int(round(self.h - bb.y0))))

    def xpix(self, i, x):
        x = np.atleast_1d(np.asarray(x, dtype=float))
        return self._tf[i].transform(np.column_stack([x, np.zeros_like(x)]))[:, 0]

    def ypix(self, i, y):
        y = np.atleast_1d(np.asarray(y, dtype=float))
        return self.h - self._tf[i].transform(np.column_stack([np.zeros_like(y), y]))[:, 1]

    def with_cursor(self, x, color=INK):
        """Copy of the plot with a vertical line at data ``x`` through every axes."""
        out = self.img.copy()
        col = int(np.clip(round(float(self.xpix(0, x)[0])), 0, self.w - 2))
        top, bottom = self.boxes[0][1], self.boxes[-1][3]
        out[top:bottom, col:col + 2] = color
        return out


def _dark_axes(ax):
    ax.set_facecolor("black")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#6a6a6a")
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors="#c8c8c8", labelsize=8, length=3, width=0.8)


def trace_plot(width, t, traces, thresholds, on, colors, labels, row_h=62, unit="pps"):
    """Stacked intensity traces (one row per channel) on black, ON frames shaded."""
    n = len(traces)
    height = row_h * n + 46
    fig = Figure(figsize=(width / 100.0, height / 100.0), dpi=100, facecolor="black")
    FigureCanvasAgg(fig)
    axes = fig.subplots(n, 1, sharex=True, squeeze=False)[:, 0]
    fig.subplots_adjust(left=58.0 / width, right=1 - 14.0 / width, top=1 - 6.0 / height,
                        bottom=38.0 / height, hspace=0.16)
    for ax, y, thr, m, col, lab in zip(axes, traces, thresholds, on, colors, labels):
        _dark_axes(ax)
        ax.fill_between(t, 0, 1, where=np.asarray(m, dtype=bool), step="mid",
                        transform=ax.get_xaxis_transform(), color=col, alpha=0.25, lw=0)
        ax.plot(t, y, color=col, lw=1.0)
        if np.isfinite(thr):
            ax.axhline(thr, color="#9a9a9a", lw=0.7)
        ax.set_xlim(t[0], t[-1] if t[-1] > t[0] else t[0] + 1)
        ax.yaxis.set_major_locator(MaxNLocator(3))
        ax.yaxis.set_major_formatter(EngFormatter(sep=""))
        ax.text(0.006, 0.93, lab, transform=ax.transAxes, color="white", fontsize=9,
                va="top", ha="left",
                bbox=dict(facecolor="black", edgecolor="none", alpha=0.6, pad=1.5))
    axes[-1].set_xlabel(f"Time (s)        traces in {unit}; shaded = ON; grey line = threshold",
                        color="#c8c8c8", fontsize=8)
    return StaticPlot(fig, list(axes))


# ---------------------------------------------------------------------------
# Small image helpers
# ---------------------------------------------------------------------------
def _crop_stack(frames, idx, r, c, half):
    """Square cut-outs ``(len(idx), 2*half+1, 2*half+1)`` around (r, c), zero-padded
    where they leave the frame."""
    T, H, W = frames.shape
    n = 2 * half + 1
    out = np.zeros((len(idx), n, n), dtype=np.float32)
    r0, r1, c0, c1 = max(r - half, 0), min(r + half + 1, H), max(c - half, 0), min(c + half + 1, W)
    if r1 <= r0 or c1 <= c0 or not len(idx):
        return out
    lo, hi, step = idx[0], idx[-1] + 1, (idx[1] - idx[0] if len(idx) > 1 else 1)
    block = np.array(frames[lo:hi:step, r0:r1, c0:c1], dtype=np.float32)
    out[:, r0 - (r - half):r1 - (r - half), c0 - (c - half):c1 - (c - half)] = block
    return out


def _ring(half, inner):
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1]
    return np.hypot(yy, xx) >= inner


def _upscale(a, s):
    return np.repeat(np.repeat(a, s, axis=0), s, axis=1)


def _framed(panel_rgb, color, width=3):
    """Panel with a border of ``color`` drawn around it (the image is not covered)."""
    h, w = panel_rgb.shape[:2]
    out = np.empty((h + 2 * width, w + 2 * width, 3), dtype=np.uint8)
    out[:] = color
    out[width:-width, width:-width] = panel_rgb
    return out


def _text(draw, xy, s, size, fill=INK, anchor="la", bold=False):
    draw.text(xy, s, font=_font(size, bold), fill=fill, anchor=anchor)


# ---------------------------------------------------------------------------
# MCL: one particle, channels side by side
# ---------------------------------------------------------------------------
def psf_video(frames, centers_rc, channels, colors, traces, on, thresholds, cycle_s, *,
              half=7, scale=14, idx=None, vmax=None, share_scale=False, gamma=1.0, merged=True,
              title="", cps_factor=1.0, flip=True, unit="pps"):
    """
    Frames of one particle: each channel's cut-out in that channel's colour,
    optionally their overlay, and below them the traces with a time cursor.

    ``centers_rc``  (C, 2) integer global (row, col) of the particle in each channel
    ``traces``, ``on``  (C, T) for the whole movie; ``thresholds`` (C,)
    ``idx``         frame numbers to render (default all)
    ``vmax``        (C,) full-colour level in pps per pixel above the local
                    background; by default each channel's own 99.9th percentile,
                    or the largest of those for all when ``share_scale``
    A panel's border lights up in the channel colour while that channel is ON.
    """
    C = len(channels)
    T = int(frames.shape[0])
    idx = frame_indices(T) if idx is None else list(idx)
    n = 2 * half + 1
    ring = _ring(half, max(half - 1.5, 3.0))
    crops = np.zeros((C, len(idx), n, n), dtype=np.float32)
    for c in range(C):
        st = _crop_stack(frames, idx, int(centers_rc[c][0]), int(centers_rc[c][1]), half)
        st -= st[:, ring].mean(axis=1)[:, None, None]
        crops[c] = st * cps_factor
    if vmax is None:
        vmax = np.zeros(C)
        for c in range(C):
            noise = 1.4826 * np.median(np.abs(crops[c][:, ring]))
            vmax[c] = max(np.percentile(crops[c], 99.9), 6.0 * noise, 1e-9)
        if share_scale:
            vmax[:] = vmax.max()
    vmax = np.asarray(vmax, dtype=float)
    rgbs = [np.array(to_rgb(col)) for col in colors]

    P, gap, margin, border = n * scale, 12, 16, 3
    n_panels = C + (1 if merged and C > 1 else 0)
    cell = P + 2 * border
    width = max(2 * margin + n_panels * cell + (n_panels - 1) * gap, 640)
    x_panels = [margin + j * (cell + gap) for j in range(n_panels)]
    top_title, top_labels = 12, 44
    y_panels = top_labels + 24
    y_plot = y_panels + cell + 12

    t_all = np.arange(T) * cycle_s
    sel = slice(idx[0], idx[-1] + 1)
    plot = trace_plot(width, t_all[sel], [tr[sel] for tr in traces], thresholds,
                      [m[sel] for m in on], colors, list(channels), unit=unit)
    height = y_plot + plot.h + 8
    height += height % 2
    width += width % 2
    base = np.zeros((height, width, 3), dtype=np.uint8)

    for k, f in enumerate(idx):
        canvas = base.copy()
        strip = plot.with_cursor(t_all[f])
        canvas[y_plot:y_plot + plot.h, :plot.w] = strip[:, :width]
        merged_rgb = np.zeros((n, n, 3))
        for c in range(C):
            v = np.clip(crops[c, k] / vmax[c], 0, 1) ** gamma
            if flip:
                v = v[::-1]
            merged_rgb += v[..., None] * rgbs[c]
            panel = (_upscale(v, scale)[..., None] * rgbs[c] * 255).astype(np.uint8)
            is_on = bool(on[c][f])
            canvas[y_panels:y_panels + cell, x_panels[c]:x_panels[c] + cell] = _framed(
                panel, _rgb255(colors[c]) if is_on else OFF_FRAME, border)
        if n_panels > C:
            panel = (_upscale(np.clip(merged_rgb, 0, 1), scale) * 255).astype(np.uint8)
            canvas[y_panels:y_panels + cell, x_panels[C]:x_panels[C] + cell] = _framed(
                panel, OFF_FRAME, border)
        pil = Image.fromarray(canvas)
        d = ImageDraw.Draw(pil)
        _text(d, (margin, top_title), title, 15, bold=True)
        _text(d, (width - margin, top_title), f"{t_all[f]:7.2f} s    frame {f + 1}/{T}", 15,
              anchor="ra")
        for c in range(C):
            x = x_panels[c]
            d.rectangle([x, top_labels + 3, x + 11, top_labels + 14], fill=_rgb255(colors[c]))
            _text(d, (x + 18, top_labels), str(channels[c]), 14)
            is_on = bool(on[c][f])
            _text(d, (x + cell, top_labels), "ON" if is_on else "off", 14,
                  fill=INK if is_on else INK_DIM, anchor="ra", bold=is_on)
        if n_panels > C:
            _text(d, (x_panels[C], top_labels), "Merged", 14)
        yield np.asarray(pil)


# ---------------------------------------------------------------------------
# MCL: the whole field, channels merged
# ---------------------------------------------------------------------------
def merged_limits(frames, regions, channels, avg=1, n_sample=40, saturate_pct=0.05,
                  black_sigma=3.5):
    """
    Default display range per channel in camera counts above the frame's
    baseline: black at ``black_sigma`` noise sigmas, full colour where
    ``saturate_pct`` % of pixels clip. Estimated on ``n_sample`` frames spread
    through the movie (each averaged over ``avg`` frames, as the video will be).
    """
    T = int(frames.shape[0])
    picks = np.unique(np.linspace(0, max(T - avg, 0), min(n_sample, T)).astype(int))
    vals = {ch: [] for ch in channels}
    for f in picks:
        frame = np.array(frames[f:f + avg], dtype=np.float32).mean(axis=0)
        for ch in channels:
            q = regions[ch].crop(frame)
            vals[ch].append((q - np.median(q)).ravel())
    out = {}
    for ch in channels:
        v = np.concatenate(vals[ch])
        sigma = 1.4826 * np.median(np.abs(v))
        lo = black_sigma * sigma
        hi = float(np.percentile(v, 100.0 - saturate_pct))
        out[ch] = (float(lo), hi if hi > lo else float(lo + max(sigma, 1.0)))
    return out


def merged_video(frames, regions, channels, mats, ref_shape, colors, limits, cycle_s, *,
                 roi=None, scale=2, idx=None, avg=1, gamma=1.0, pix_um=None, scalebar_um=None,
                 show_time=True, show_legend=True, marker=None, flip=True):
    """
    Frames of the registered channels overlaid as an additive colour image.

    ``mats``    channel -> 3x3 matrix onto the reference channel
    ``limits``  channel -> (black, full colour) in camera counts above the
                frame's baseline (see :func:`merged_limits`)
    ``roi``     (row0, row1, col0, col1) of the reference channel to show
    ``marker``  (x, y) in the reference channel to circle
    ``avg``     running average over this many frames
    """
    from tools import mcl_merge as mm
    T = int(frames.shape[0])
    idx = frame_indices(T) if idx is None else list(idx)
    h, w = ref_shape
    r0, r1, c0, c1 = roi if roi is not None else (0, h, 0, w)
    rgbs = {ch: np.array(to_rgb(colors[ch]), dtype=np.float32) for ch in channels}
    out_h, out_w = (r1 - r0) * scale, (c1 - c0) * scale
    fs = int(np.clip(out_h / 28, 11, 26))
    pad = max(6, fs // 2)
    for f in idx:
        lo_f = max(f - avg + 1, 0)
        frame = np.array(frames[lo_f:f + 1], dtype=np.float32).mean(axis=0)
        rgb = np.zeros((r1 - r0, c1 - c0, 3), dtype=np.float32)
        for ch in channels:
            q = regions[ch].crop(frame)
            lo, hi = limits[ch]
            warped = mm.warp_to_reference(q - np.median(q), mats[ch], (h, w))[r0:r1, c0:c1]
            v = np.clip((np.nan_to_num(warped, nan=lo) - lo) / (hi - lo), 0, 1)
            if gamma != 1.0:
                v = v ** gamma
            rgb += v[..., None] * rgbs[ch]
        rgb = np.clip(rgb, 0, 1)
        if flip:
            rgb = rgb[::-1]
        pil = Image.fromarray((_upscale(rgb, scale) * 255).astype(np.uint8))
        d = ImageDraw.Draw(pil)
        if show_time:
            _text(d, (pad, pad), f"{f * cycle_s:6.2f} s", fs)
        if show_legend:
            y = pad
            for ch in channels:
                _text(d, (out_w - pad, y), str(ch), fs, anchor="ra")
                tw = d.textlength(str(ch), font=_font(fs))
                sw = int(fs * 0.7)
                x_sw = out_w - pad - tw - sw - 6
                d.rectangle([x_sw, y + fs * 0.25, x_sw + sw, y + fs * 0.25 + sw],
                            fill=_rgb255(colors[ch]))
                y += int(fs * 1.35)
        if pix_um and scalebar_um:
            length = scalebar_um / pix_um * scale
            if length < out_w - 4 * pad:
                x1, yb = out_w - 2 * pad, out_h - 2 * pad
                d.line([x1 - length, yb, x1, yb], fill=INK, width=max(3, fs // 5))
                _text(d, (x1 - length / 2, yb - 6), f"{scalebar_um:g} µm", fs, anchor="mb")
        if marker is not None:
            mx = (marker[0] - c0) * scale + scale / 2
            my = (marker[1] - r0) * scale + scale / 2
            if flip:
                my = out_h - my
            rad = 6 * scale
            d.ellipse([mx - rad, my - rad, mx + rad, my + rad], outline=INK, width=1)
        yield np.asarray(pil)


# ---------------------------------------------------------------------------
# Nikon: one particle with its spectrum
# ---------------------------------------------------------------------------
def _spectrum_plot(width, height, wavelengths, ref_curves, ylim, strip_px, unit):
    """Axes for the per-frame spectrum (drawn once) with room above for the
    streak image. ``ref_curves`` is a list of (label, y, colour)."""
    fig = Figure(figsize=(width / 100.0, height / 100.0), dpi=100, facecolor="black")
    FigureCanvasAgg(fig)
    ax = fig.add_axes([70.0 / width, 44.0 / height, 1 - 84.0 / width,
                       1 - (44.0 + strip_px + 34.0) / height])
    _dark_axes(ax)
    for label, y, col in ref_curves:
        ax.plot(wavelengths, y, color=col, lw=1.0, label=label)
    ax.axhline(0, color="#4a4a4a", lw=0.7)
    ax.set_xlim(float(np.min(wavelengths)), float(np.max(wavelengths)))
    ax.set_ylim(*ylim)
    ax.yaxis.set_major_locator(MaxNLocator(4))
    ax.yaxis.set_major_formatter(EngFormatter(sep=""))
    ax.set_xlabel("Wavelength (nm)", color="#c8c8c8", fontsize=9)
    ax.set_ylabel(f"Intensity ({unit})", color="#c8c8c8", fontsize=9)
    if ref_curves:
        leg = ax.legend(loc="upper right", fontsize=8, frameon=False, handlelength=1.6)
        for txt in leg.get_texts():
            txt.set_color("#e0e0e0")
    return StaticPlot(fig, [ax])


def spectrum_video(frames, center_rc, xs, ys, wavelengths, spectra, trace, on, threshold,
                   cycle_s, *, half=7, scale=16, idx=None, vmax=None, strip_rows=8,
                   avg_rows=2, title="", cps_factor=1.0, color="#FFFFFF", on_color="#FFD23F",
                   unit="pps/px", trace_unit="pps", avg=1):
    """
    Frames of one Nikon particle: its image, the dispersed streak around its
    spectrum row (resampled onto a linear wavelength axis) and the spectrum of
    that frame, above the intensity trace.

    ``frames``    the displayed (vertically flipped) movie
    ``spectra``   (T, n) per-frame spectra as :func:`blinking_core.extract_spectra`
                  returns them, already scaled to ``unit``
    ``avg``       running average of the spectrum line over this many frames
    The faint curves are the mean spectrum over ON and over OFF frames.
    """
    from tools import blinking_core as bc
    T, H, W = frames.shape
    idx = frame_indices(T) if idx is None else list(idx)
    wavelengths = np.asarray(wavelengths, dtype=float)
    n = 2 * half + 1
    ring = _ring(half, max(half - 1.5, 3.0))
    crops = _crop_stack(frames, idx, int(center_rc[0]), int(center_rc[1]), half)
    crops -= crops[:, ring].mean(axis=1)[:, None, None]
    crops *= cps_factor
    if vmax is None:
        noise = 1.4826 * np.median(np.abs(crops[:, ring]))
        vmax = max(np.percentile(crops, 99.9), 6.0 * noise, 1e-9)

    # Streak: rows ys +- strip_rows, the spectral columns Get Spectra samples.
    ry = int(round(ys))
    rows = np.arange(ry - strip_rows, ry + strip_rows + 1)
    xq = np.linspace(xs - bc.SPEC_LEFT, xs + bc.SPEC_RIGHT, bc.SPEC_NPTS)
    x0 = np.clip(np.floor(xq).astype(int), 0, W - 2)
    frac = np.clip(xq - x0, 0, 1).astype(np.float32)
    valid = (rows >= 0) & (rows < H)
    ca, cb = int(x0.min()), int(x0.max()) + 2
    lo, hi, step = idx[0], idx[-1] + 1, (idx[1] - idx[0] if len(idx) > 1 else 1)
    blk = np.array(frames[lo:hi:step, max(rows[0], 0):min(rows[-1], H - 1) + 1, ca:cb],
                   dtype=np.float32)
    full = np.zeros((len(idx), len(rows), cb - ca), dtype=np.float32)
    full[:, valid] = blk
    streak = full[:, :, x0 - ca] * (1 - frac) + full[:, :, x0 - ca + 1] * frac
    streak -= np.median(streak, axis=(1, 2), keepdims=True)
    streak *= cps_factor
    s_lo = 1.4826 * np.median(np.abs(streak)) * 1.5
    s_hi = max(np.percentile(streak, 99.8), s_lo * 4, 1e-9)

    spectra = np.asarray(spectra, dtype=float)
    on = np.asarray(on, dtype=bool)
    refs = []
    if on.any():
        refs.append(("mean while ON", spectra[on].mean(axis=0), "#E8A33D"))
    if (~on).any():
        refs.append(("mean while OFF", spectra[~on].mean(axis=0), "#7f8ea3"))
    y_hi = float(np.percentile(spectra, 99.9)) * 1.1
    y_lo = float(min(0.0, np.percentile(spectra, 0.5)))
    if not y_hi > y_lo:
        y_hi = y_lo + 1.0

    margin, border = 16, 3
    P = n * scale
    cell = P + 2 * border
    row_px = 7
    strip_px = len(rows) * row_px
    right_w = 760
    width = 2 * margin + cell + 20 + right_w
    top = 44
    block_h = max(cell + 60, strip_px + 300)
    spec = _spectrum_plot(right_w, block_h, wavelengths, refs, (y_lo, y_hi), strip_px, unit)
    ax_l, ax_t, ax_r, ax_b = spec.boxes[0]
    # Each pixel column of the axes -> wavelength -> position along the streak.
    px_wl = np.interp(np.arange(ax_l, ax_r), spec.xpix(0, wavelengths[np.argsort(wavelengths)]),
                      np.sort(wavelengths))
    order = np.argsort(wavelengths)
    px_pos = np.interp(px_wl, wavelengths[order], np.arange(len(wavelengths))[order])
    p0 = np.clip(np.floor(px_pos).astype(int), 0, len(wavelengths) - 2)
    pf = (px_pos - p0).astype(np.float32)
    # Colour bar along the bottom of the axes: what each wavelength looks like.
    bar = np.array([wavelength_to_rgb(v) for v in px_wl])
    spec.img[ax_b - 5:ax_b, ax_l:ax_r] = (bar * 255).astype(np.uint8)[None]
    strip_top = ax_t - strip_px - 12

    t_all = np.arange(T) * cycle_s
    sel = slice(idx[0], idx[-1] + 1)
    plot = trace_plot(width, t_all[sel], [np.asarray(trace)[sel]], [threshold], [on[sel]],
                      [on_color], ["Image"], row_h=96, unit=trace_unit)
    y_plot = top + block_h + 10
    height = y_plot + plot.h + 8
    height += height % 2
    width += width % 2
    x_right = margin + cell + 20
    rgb = np.array(to_rgb(color))
    yy = spec.ypix(0, [y_lo, y_hi])
    xw = spec.xpix(0, wavelengths)

    for k, f in enumerate(idx):
        canvas = np.zeros((height, width, 3), dtype=np.uint8)
        canvas[y_plot:y_plot + plot.h, :plot.w] = plot.with_cursor(t_all[f])[:, :width]
        block = spec.img.copy()
        # streak image above the axes, on the same wavelength axis
        st = streak[k][:, p0] * (1 - pf) + streak[k][:, p0 + 1] * pf
        sv = np.clip((st - s_lo) / (s_hi - s_lo), 0, 1)
        simg = (np.repeat(sv, row_px, axis=0)[..., None] * 255).astype(np.uint8)
        block[strip_top:strip_top + strip_px, ax_l:ax_r] = simg
        # the rows that are averaged into the spectrum
        mid = strip_top + strip_rows * row_px
        for edge in (mid - avg_rows * row_px, mid + (avg_rows + 1) * row_px):
            block[edge:edge + 1, ax_l - 8:ax_l - 2] = (255, 210, 63)
            block[edge:edge + 1, ax_r + 2:ax_r + 8] = (255, 210, 63)
        pil_block = Image.fromarray(block)
        d = ImageDraw.Draw(pil_block)
        a = max(f - avg + 1, 0)
        y = spectra[a:f + 1].mean(axis=0)
        ypx = np.clip(yy[0] + (y - y_lo) / (y_hi - y_lo) * (yy[1] - yy[0]), ax_t, ax_b - 6)
        d.line(list(zip(xw.tolist(), ypx.tolist())), fill=INK, width=2, joint="curve")
        _text(d, (ax_l, strip_top - 6), "dispersed image (rows averaged between the marks)",
              11, fill=INK_DIM, anchor="lb")
        canvas[top:top + block_h, x_right:x_right + right_w] = np.asarray(pil_block)

        v = np.clip(crops[k] / vmax, 0, 1)
        panel = (_upscale(v, scale)[..., None] * rgb * 255).astype(np.uint8)
        is_on = bool(on[f])
        canvas[top + 24:top + 24 + cell, margin:margin + cell] = _framed(
            panel, _rgb255(on_color) if is_on else OFF_FRAME, border)
        pil = Image.fromarray(canvas)
        d = ImageDraw.Draw(pil)
        _text(d, (margin, 12), title, 15, bold=True)
        _text(d, (width - margin, 12), f"{t_all[f]:7.2f} s    frame {f + 1}/{T}", 15, anchor="ra")
        _text(d, (margin, top), "Image", 14)
        _text(d, (margin + cell, top), "ON" if is_on else "off", 14,
              fill=INK if is_on else INK_DIM, anchor="ra", bold=is_on)
        yield np.asarray(pil)
