import sif_parser
import numpy as np
import pandas as pd
from skimage.feature import peak_local_max
from skimage.feature import blob_log


from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.mixture import GaussianMixture

import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.colors import LogNorm
from matplotlib.colors import Normalize

import seaborn as sns

from scipy.ndimage import zoom
from scipy.ndimage import gaussian_filter
from scipy.optimize import curve_fit
from scipy.optimize import least_squares
from scipy.stats import norm

from datetime import date

import streamlit as st
import io
import re
import os
import math
import textwrap

import plotly.express as px
import plotly.graph_objects as go


def install_canvas_image_compat():
    """Make ``streamlit_drawable_canvas`` work on current Streamlit.

    The canvas package does ``import streamlit.elements.image as st_image`` and then calls
    ``st_image.image_to_url(image, width:int, clamp, channels, output_format, image_id)`` when
    rendering a background image. Streamlit has since moved that function to
    ``streamlit.elements.lib.image_utils`` (so the attribute lookup raises ``AttributeError:
    module 'streamlit.elements.image' has no attribute 'image_to_url'``) and retyped the 2nd
    argument from an int width to a ``layout_config`` object accessed as ``layout_config.width``.

    This resolves the real implementation and reinstates it under the old name, wrapping the int
    width in a minimal duck-typed object when the new signature expects one. The lookup happens
    at call time, so this only has to run before the first ``st_canvas()`` call.

    Every tool that uses the canvas must call this; the patch is process-wide, so a tool that
    skips it works only by luck when another tool imported first. Idempotent.
    """
    import streamlit.elements.image as st_image

    if getattr(st_image, "_canvas_compat_shim", False):
        return

    try:
        from streamlit.elements.lib.image_utils import image_to_url as _real_itu
    except ImportError:
        _real_itu = getattr(st_image, "image_to_url", None)

    uses_layout_config = False
    if _real_itu is not None:
        try:
            import inspect
            params = list(inspect.signature(_real_itu).parameters)
            uses_layout_config = len(params) >= 2 and params[1] == "layout_config"
        except (TypeError, ValueError):
            pass

    class _LayoutShim:
        __slots__ = ("width", "height")

        def __init__(self, width):
            self.width = width if isinstance(width, int) else None
            self.height = None

    def _canvas_image_to_url(image, width, clamp, channels, output_format, image_id,
                             allow_emoji=False):
        if _real_itu is None:
            return ""
        if uses_layout_config:
            return _real_itu(image, _LayoutShim(width), clamp, channels, output_format, image_id)
        return _real_itu(image, width, clamp, channels, output_format, image_id)

    st_image.image_to_url = _canvas_image_to_url
    st_image._canvas_compat_shim = True


def HWT_aesthetic():
    sns.set_style("ticks")
    sns.set_context("notebook", font_scale=1.5,
                    rc={"lines.linewidth": 2.5,
                        "axes.labelsize": 14,
                        "axes.titlesize": 16})
    palette = sns.color_palette("colorblind")  # pref'd are colorblind, tab20c, muted6
    sns.set_palette(palette)
    sns.despine()
    return palette 

def file_uploader_with_clear(label, *, key, clear_label="Clear all",
                             on_clear=None, **uploader_kwargs):
    """``st.file_uploader`` paired with a button that clears all selected files.

    Streamlit only resets a file_uploader when its widget ``key`` changes, so we
    keep a per-uploader nonce in ``st.session_state`` and bump it from the
    button's ``on_click`` (which runs before widgets are rebuilt on the next
    run), forcing a fresh, empty uploader. ``key`` must be unique per uploader.

    Pass ``on_clear`` to run extra cleanup (e.g. clearing a cache) when cleared.
    Any other keyword args are forwarded to ``st.file_uploader``.

    A multi-file uploader also warns when the same file name is in the list more
    than once (see :func:`warn_duplicate_uploads`).
    """
    nonce_key = f"__uploader_nonce_{key}"
    st.session_state.setdefault(nonce_key, 0)

    def _clear():
        st.session_state[nonce_key] += 1
        if on_clear is not None:
            on_clear()

    files = st.file_uploader(
        label, key=f"{key}__{st.session_state[nonce_key]}", **uploader_kwargs
    )
    warn_duplicate_uploads(files)
    st.button(clear_label, key=f"{key}__clear_btn", on_click=_clear,
              disabled=not files)
    return files


def find_duplicate_uploads(files):
    """Names that appear more than once in a list of uploaded files.

    Returns ``[(name, count, same_size), ...]`` in upload order. Names are compared
    whole (stem and extension) and case-insensitively, as Windows does. ``same_size``
    is False when the copies differ in size, i.e. they are different files that only
    share a name (say, from two folders) rather than one file added twice.
    """
    groups = {}
    for f in files if isinstance(files, (list, tuple)) else []:
        groups.setdefault(f.name.casefold(), []).append(f)
    return [(group[0].name, len(group), len({getattr(f, "size", None) for f in group}) == 1)
            for group in groups.values() if len(group) > 1]


def warn_duplicate_uploads(files):
    """Show a warning under an uploader if any file name was uploaded more than once.

    Streamlit keeps every copy in the list, so a file dropped in twice is analysed
    twice and counted twice in the pooled results. Returns the duplicates found
    (see :func:`find_duplicate_uploads`).
    """
    dupes = find_duplicate_uploads(files)
    if dupes:
        listed = ", ".join(
            f"`{name}` (×{count}{'' if same_size else ', different sizes'})"
            for name, count, same_size in dupes)
        st.warning(
            f"Uploaded more than once: {listed}. Every copy is analysed, so remove the "
            "extras (the ✕ next to each file) to avoid repeating data.",
            icon="⚠️")
    return dupes


def integrate_sif(sif, threshold=1, region='all', signal='UCNP', pix_size_um = 0.1, sig_threshold = 0.3, min_distance = 5, roi=None,
                  crowded=False, threshold_roi=None):
    """Detect and fit the PSFs in one .sif frame, cropped to ``region`` or ``roi``.

    The peak cut-off is ``mean + threshold * std`` of the smoothed crop, so it
    depends on how much dark surround the crop holds. ``threshold_roi`` (slice
    bounds ``(row0, row1, col0, col1)`` into the full frame) sets it from that
    box instead, which lets a caller move or resize the analysed crop without
    changing how sensitive the detection is.
    """
    image_data, metadata = sif_parser.np_open(sif, ignore_corrupt=True)
    image_data = image_data[0]  # (H, W)

    gainDAC = metadata['GainDAC']
    if gainDAC == 0:
        gainDAC =1 #account for gain turned off
    exposure_time = metadata['ExposureTime']
    accumulate_cycles = metadata['AccumulatedCycles']

    # Normalize counts → photons
    image_data_cps = image_data * (5.0 / gainDAC) / exposure_time / accumulate_cycles

    radius_um_fine = 0.5
    radius_pix_fine = int(radius_um_fine / pix_size_um)

    # --- Crop image if region specified ---
    full_image_cps = image_data_cps
    region = str(region)
    if roi is not None:
        # User-drawn rectangular ROI (raw-array slice bounds); overrides region.
        row0, row1, col0, col1 = roi
        image_data_cps = image_data_cps[row0:row1, col0:col1]
    elif region == '3':
        image_data_cps = image_data_cps[0:256, 0:256]
    elif region == '4':
        image_data_cps = image_data_cps[0:256, 256:512]
    elif region == '1':
        image_data_cps = image_data_cps[256:512, 0:256]
    elif region == '2':
        image_data_cps = image_data_cps[256:512, 256:512]
    elif region == 'custom': #accounting for misaligned 638 beam on 250610
        image_data_cps = image_data_cps[312:512, 56:256]
    elif region == "Mr Beam":
        image_data_cps = image_data_cps[-280:, :280]

    # else → 'all': use full image

    # --- Detect peaks ---
    smoothed_image = gaussian_filter(image_data_cps, sigma=1)
    threshold_stats = smoothed_image
    if threshold_roi is not None:
        t_row0, t_row1, t_col0, t_col1 = threshold_roi
        threshold_stats = gaussian_filter(full_image_cps[t_row0:t_row1, t_col0:t_col1], sigma=1)
    threshold_abs = np.mean(threshold_stats) + threshold * np.std(threshold_stats)

    if signal == 'UCNP':
        coords = peak_local_max(smoothed_image, min_distance=min_distance, threshold_abs=threshold_abs)
    else:
        blobs = blob_log(smoothed_image, min_sigma=1, max_sigma=3, num_sigma=5, threshold=5 * threshold)
        coords = blobs[:, :2]

    #print(f"{os.path.basename(sif)}: Found {len(coords)} peaks in region {region}")

    metadata_dict = {
        'gainDAC': gainDAC,
        'exposure_time_sec': exposure_time,
        'accumulated_cycles': accumulate_cycles
    }
    if crowded:
        sigma_ub_um = 0.8 if region == '4' else 0.5
        df = fit_psfs_crowded(image_data_cps, coords, radius_pix=radius_pix_fine,
                              pix_size_um=pix_size_um, sigma_ub_um=sigma_ub_um,
                              sig_threshold=sig_threshold, threshold_abs=threshold_abs,
                              min_distance=min_distance)
        for k, v in metadata_dict.items():
            df[k] = v
        return df, image_data_cps, metadata_dict

    results = []
    for center_y, center_x in coords:
        # Extract subregion
        sub_img, x0_idx, y0_idx = extract_subregion(image_data_cps, center_x, center_y, radius_pix_fine)

        # Refine peak
        blurred = gaussian_filter(sub_img, sigma=1)
        local_peak = peak_local_max(blurred, num_peaks=1)
        if local_peak.shape[0] == 0:
            continue
        local_y, local_x = local_peak[0]
        center_x_refined = x0_idx + local_x
        center_y_refined = y0_idx + local_y

        # Extract finer subregion
        sub_img_fine, x0_idx_fine, y0_idx_fine = extract_subregion(
            image_data_cps, center_x_refined, center_y_refined, radius_pix_fine
        )

        interp_size = 20
        sub_img_interp = zoom(sub_img_fine, interp_size / sub_img_fine.shape[0], order=1)
        H, W = sub_img_interp.shape
        x_indices, y_indices = np.meshgrid(np.arange(W), np.arange(H))
        x_coords = ((x_indices / (W-1)) * (sub_img_fine.shape[1]-1) + x0_idx_fine) * pix_size_um
        y_coords = ((y_indices / (H-1)) * (sub_img_fine.shape[0]-1) + y0_idx_fine) * pix_size_um
        x_flat = x_coords.ravel()
        y_flat = y_coords.ravel()
        z_flat = sub_img_interp.ravel()

        # Initial guess
        amp_guess = np.max(sub_img_fine)
        offset_guess = np.min(sub_img_fine)
        x0_guess = center_x_refined * pix_size_um
        y0_guess = center_y_refined * pix_size_um
        sigma_guess = 0.3
        p0 = [amp_guess, x0_guess, sigma_guess, y0_guess, sigma_guess, offset_guess]

        # Fit
        try:
            #popt, _ = curve_fit(gaussian2d, (x_flat, y_flat), z_flat, p0=p0)
            def residuals(params, x, y, z):
                A, x0, sx, y0, sy, offset = params
                model = A * np.exp(-((x - x0)**2 / (2 * sx**2) + (y - y0)**2 / (2 * sy**2))) + offset
                return model - z

            region = str(region)
            if region == '4':
                sigma_ub = 0.8 #for wider NIR peaks
            else:
                sigma_ub = 0.5

            lb = [1, x0_guess - 1, 0.0, y0_guess - 1, 0.0, 0.0]
            ub = [2 * amp_guess, x0_guess + 1, sigma_ub, y0_guess + 1, sigma_ub, offset_guess * 1.2]

            # Perform fit
            res = least_squares(residuals, p0, args=(x_flat, y_flat, z_flat), bounds=(lb, ub))
            popt = res.x
            amp_fit, x0_fit, sigx_fit, y0_fit, sigy_fit, offset_fit = popt
            brightness_fit = 2 * np.pi * amp_fit * sigx_fit * sigy_fit / pix_size_um**2
            roi_min = np.min(sub_img_fine)
            #brightness_integrated = np.sum(sub_img_fine) - sub_img_fine.size * roi_min
            brightness_integrated = np.sum(sub_img_fine) - sub_img_fine.size * offset_fit

            if brightness_integrated > 1e9 or brightness_integrated < 1:
                print(f"Excluded peak for brightness {brightness_integrated:.2e}")
                continue
            EPS = 1e-3
            if sigx_fit > sig_threshold + EPS or sigy_fit > sig_threshold + EPS:
                continue

            # Note: coordinates are already RELATIVE to cropped image
            results.append({
                'x_pix': center_x_refined,
                'y_pix': center_y_refined,
                'x_um': x0_fit,
                'y_um': y0_fit,
                'amp_fit': amp_fit,
                'sigx_fit': sigx_fit,
                'sigy_fit': sigy_fit,
                'brightness_fit': brightness_fit,
                'brightness_integrated': brightness_integrated,
                'gainDAC': gainDAC,
                'exposure_time_sec': exposure_time,
                'accumulated_cycles': accumulate_cycles

            })

        except RuntimeError:
            continue

    metadata_dict = {
        'gainDAC': gainDAC,
        'exposure_time_sec': exposure_time,
        'accumulated_cycles': accumulate_cycles
    }
    df = pd.DataFrame(results)
    return df, image_data_cps, metadata_dict
    
def fit_psfs_crowded(image, coords, radius_pix=5, pix_size_um=0.1, sigma_ub_um=0.5,
                     sig_threshold=0.3, threshold_abs=None, min_distance=3, passes=2):
    """Fit every detected PSF together with the neighbours that overlap its window.

    The default fit in :func:`integrate_sif` models each window as one Gaussian plus a
    flat offset, and first "refines" the detection to the brightest pixel in its window.
    In dense fields both go wrong: the refinement jumps onto a brighter neighbour (two
    detections end up on the same particle), and light from neighbours inside the window
    inflates the fitted width and brightness, so the fit is distorted or rejected by the
    width cut.

    Here each PSF is fitted on raw pixels (no upsampling) as a sum of Gaussians: itself
    plus every other detection whose centre lies within ``radius_pix + 3`` px (close
    enough for its light to reach the window), with one shared background. Positions are
    held within ±1 px of their detections so neighbours can't swap or merge. Only the
    target's parameters are kept; the neighbours are re-fitted as targets in their own
    windows. ``brightness_integrated`` subtracts the fitted neighbours as well as the
    background, so it measures this PSF alone. Output columns match integrate_sif, with
    sub-pixel ``x_pix``/``y_pix`` and an extra ``n_neighbors`` (how many were co-fitted).

    Heavily overlapping PSFs often don't each produce a local maximum, so the first
    detection misses some and their light is absorbed by a neighbour's fit. With
    ``passes=2`` (and a ``threshold_abs``), every fitted PSF is subtracted, peaks are
    searched for in what is left, and everything is fitted again with those added.
    """
    img = np.asarray(image, dtype=float)
    pts = np.asarray(coords, dtype=float).reshape(-1, 2)        # (row, col)
    if pts.size == 0:
        return pd.DataFrame()
    for _ in range(max(int(passes), 1) - 1):
        if threshold_abs is None:
            break
        first = _fit_crowded_pass(img, pts, radius_pix, pix_size_um, sigma_ub_um)
        if not first:
            break
        H, W = img.shape
        yy, xx = np.mgrid[0:H, 0:W]
        fitted = np.zeros_like(img)
        for f in first:
            r = int(4 * max(f['sx'], f['sy'])) + 1
            ys = slice(max(int(f['y']) - r, 0), min(int(f['y']) + r + 1, H))
            xs = slice(max(int(f['x']) - r, 0), min(int(f['x']) + r + 1, W))
            fitted[ys, xs] += f['A'] * np.exp(-((xx[ys, xs] - f['x']) ** 2 / (2 * f['sx'] ** 2)
                                                + (yy[ys, xs] - f['y']) ** 2 / (2 * f['sy'] ** 2)))
        residual = gaussian_filter(img - fitted, sigma=1)
        extra = peak_local_max(residual, min_distance=max(int(min_distance), 1),
                               threshold_abs=threshold_abs).astype(float)
        known = np.array([[f['y'], f['x']] for f in first])
        if len(extra):
            dist = np.hypot(*(extra[:, None, :] - known[None, :, :]).transpose(2, 0, 1))
            extra = extra[dist.min(axis=1) >= 2.0]
        if not len(extra):
            break
        pts = np.vstack([known, extra])
    return _crowded_rows_to_df(
        _fit_crowded_pass(img, pts, radius_pix, pix_size_um, sigma_ub_um),
        pix_size_um, sig_threshold)


def _fit_crowded_pass(img, pts, radius_pix, pix_size_um, sigma_ub_um):
    """One neighbour-aware fit of every point in ``pts`` (see fit_psfs_crowded).
    Returns raw per-PSF fits in pixel units, without any quality cuts."""
    H, W = img.shape
    r = int(radius_pix)
    reach = r + 3
    sig_lb, sig_ub = 0.3, max(sigma_ub_um / pix_size_um, 0.6)   # px
    sig0 = min(0.15 / pix_size_um, sig_ub * 0.8)

    def gauss(xx, yy, A, x0, y0, sx, sy):
        return A * np.exp(-((xx - x0) ** 2 / (2 * sx ** 2) + (yy - y0) ** 2 / (2 * sy ** 2)))

    rows = []
    for i, (cy, cx) in enumerate(pts):
        y0i, y1i = int(max(round(cy) - r, 0)), int(min(round(cy) + r + 1, H))
        x0i, x1i = int(max(round(cx) - r, 0)), int(min(round(cx) + r + 1, W))
        sub = img[y0i:y1i, x0i:x1i]
        if sub.size < 9:
            continue
        yy, xx = np.mgrid[y0i:y1i, x0i:x1i].astype(float)
        near = np.where((np.abs(pts[:, 0] - cy) <= reach) & (np.abs(pts[:, 1] - cx) <= reach))[0]
        order = [i] + [j for j in near if j != i]                 # target first
        bg0 = float(np.percentile(sub, 10))
        peak_max = float(sub.max() - bg0) if sub.max() > bg0 else 1.0
        p0, lb, ub = [], [], []
        for j in order:
            py, px = pts[j]
            iy, ix = int(np.clip(round(py), 0, H - 1)), int(np.clip(round(px), 0, W - 1))
            a0 = max(float(img[iy, ix]) - bg0, 1e-3)
            p0 += [a0, px, py, sig0, sig0]
            lb += [0.0, px - 1, py - 1, sig_lb, sig_lb]
            ub += [max(3 * a0, 2 * peak_max, 1.0), px + 1, py + 1, sig_ub, sig_ub]
        p0.append(bg0); lb.append(min(0.0, bg0)); ub.append(max(float(np.median(sub)), bg0 + 1e-6))
        p0 = np.clip(p0, np.array(lb) + 1e-9, np.array(ub) - 1e-9)

        def model(p):
            m = np.full(sub.shape, p[-1])
            for k in range(len(order)):
                m += gauss(xx, yy, *p[5 * k:5 * k + 5])
            return m

        dx_, dy_ = xx.ravel(), yy.ravel()

        def jac(p):
            # Analytic Jacobian: finite differences would cost one model evaluation per
            # parameter (5 per co-fitted PSF) on every iteration.
            J = np.empty((dx_.size, len(p)))
            for k in range(len(order)):
                A, x0, y0, sx, sy = p[5 * k:5 * k + 5]
                ux, uy = dx_ - x0, dy_ - y0
                e = np.exp(-(ux ** 2 / (2 * sx ** 2) + uy ** 2 / (2 * sy ** 2)))
                g = A * e
                J[:, 5 * k] = e
                J[:, 5 * k + 1] = g * ux / sx ** 2
                J[:, 5 * k + 2] = g * uy / sy ** 2
                J[:, 5 * k + 3] = g * ux ** 2 / sx ** 3
                J[:, 5 * k + 4] = g * uy ** 2 / sy ** 3
            J[:, -1] = 1.0
            return J

        try:
            res = least_squares(lambda p: (model(p) - sub).ravel(), p0, jac=jac,
                                bounds=(lb, ub), x_scale="jac", max_nfev=100 * len(p0))
        except (ValueError, RuntimeError):
            continue
        p = res.x
        neighbours = model(p) - p[-1] - gauss(xx, yy, *p[:5])
        rows.append({'A': p[0], 'x': p[1], 'y': p[2], 'sx': p[3], 'sy': p[4],
                     'offset': p[-1], 'n_neighbors': len(order) - 1,
                     'integrated': float(np.sum(sub - p[-1] - neighbours))})
    return rows


def _crowded_rows_to_df(fits, pix_size_um, sig_threshold):
    """Quality cuts (same as integrate_sif), unit conversion and de-duplication."""
    EPS = 1e-3
    rows = []
    for f in fits:
        sx_um, sy_um = f['sx'] * pix_size_um, f['sy'] * pix_size_um
        if sx_um > sig_threshold + EPS or sy_um > sig_threshold + EPS:
            continue
        if f['integrated'] > 1e9 or f['integrated'] < 1:
            continue
        rows.append({
            'x_pix': f['x'], 'y_pix': f['y'],
            'x_um': f['x'] * pix_size_um, 'y_um': f['y'] * pix_size_um,
            'amp_fit': f['A'], 'sigx_fit': sx_um, 'sigy_fit': sy_um,
            'brightness_fit': 2 * np.pi * f['A'] * f['sx'] * f['sy'],
            'brightness_integrated': f['integrated'],
            'n_neighbors': f['n_neighbors'],
        })

    df = pd.DataFrame(rows)
    if len(df) > 1:
        # Two detections on one particle converge to the same spot: keep the brighter.
        df = df.sort_values('brightness_fit', ascending=False).reset_index(drop=True)
        xy = df[['x_pix', 'y_pix']].to_numpy()
        keep = np.ones(len(df), dtype=bool)
        for a in range(len(df)):
            if keep[a]:
                d = np.hypot(*(xy[a + 1:] - xy[a]).T)
                keep[a + 1:] &= d >= 1.0
        df = df[keep].sort_values(['y_pix', 'x_pix']).reset_index(drop=True)
    return df


# --- Display scaling (shared by Monomers and Dye Colocalization) ---

def particle_peak_values(image, df, half=1):
    """Peak pixel value (image units, pps) of each fitted particle: the max of the
    (2·half+1)² window around its fitted center."""
    if image is None or df is None or df.empty:
        return np.array([])
    img = np.asarray(image, dtype=float)
    h, w = img.shape[:2]
    ys = np.clip(np.rint(df['y_pix'].to_numpy()).astype(int), 0, h - 1)
    xs = np.clip(np.rint(df['x_pix'].to_numpy()).astype(int), 0, w - 1)
    return np.array([img[max(y - half, 0):y + half + 1, max(x - half, 0):x + half + 1].max()
                     for y, x in zip(ys, xs)])


def auto_display_vmax(processed, visible_pct=90.0):
    """Linear-display ceiling: the `visible_pct` percentile of fitted-particle peak
    values pooled over every processed file, so that share of particles is drawn
    within the color range and only the brightest rest saturate (instead of a few
    very bright multimers compressing everything else toward black). Pooling keeps
    the scale identical across files. With no fitted particles, falls back to the
    brightest pixel (the plain auto range) so the cap stays editable. None only
    when there are no images."""
    data = list((processed or {}).values())
    peaks = [particle_peak_values(d.get("image"), d.get("df")) for d in data]
    peaks = np.concatenate(peaks) if peaks else np.array([])
    peaks = peaks[np.isfinite(peaks)]
    if peaks.size:
        return float(np.percentile(peaks, visible_pct))
    maxes = [np.nanmax(d["image"]) for d in data
             if d.get("image") is not None and np.size(d["image"])]
    maxes = [m for m in maxes if np.isfinite(m)]
    return float(max(maxes)) if maxes else None


def gaussian(x, amp, mu, sigma):
  return amp * np.exp(-(x - mu)**2 / (2 * sigma**2))




def acquisition_title(gain=None, exposure=None, cycles=None):
    """Build the "EM Gain | Exposure | Cycles" plot title, skipping unknowns.

    Camera metadata is only available for Andor ``.sif`` acquisitions; confocal
    ``.dat``/``.msr`` data has none of it. Missing values are dropped rather than
    rendered as "N/A" (and, critically, never arithmetic'd -- multiplying the
    'N/A' placeholder used to produce a 1000x-repeated string title).
    """
    parts = []
    if gain is not None and gain != 'N/A':
        parts.append(f"EM Gain: {gain}")
    try:
        parts.append(f"Exposure: {float(exposure) * 1000:g} ms")
    except (TypeError, ValueError):
        pass
    if cycles is not None and cycles != 'N/A':
        parts.append(f"Cycles: {cycles}")
    return " | ".join(parts)


def _plotly_colorscale(cmap):
    """Coerce a colormap spec into something Plotly's ``color_continuous_scale``
    accepts.

    Named Matplotlib colormaps with a Plotly twin are mapped by name; anything
    else (including the custom ``LinearSegmentedColormap`` LUTs used by the
    visualization tools) is sampled into an explicit colorscale so custom LUTs
    survive into interactive plots instead of silently falling back.
    """
    named = {
        "magma": "Magma", "viridis": "Viridis", "plasma": "Plasma",
        "hot": "Hot", "gray": "Gray", "hsv": "HSV", "cividis": "Cividis",
        "inferno": "Inferno",
    }
    if isinstance(cmap, str):
        return named.get(cmap, "Magma")
    if callable(cmap):  # matplotlib Colormap -> sampled colorscale
        n = 32
        scale = []
        for i in range(n):
            frac = i / (n - 1)
            r, g, b = (int(round(c * 255)) for c in cmap(frac)[:3])
            scale.append([frac, f"rgb({r},{g},{b})"])
        return scale
    return cmap  # already an explicit Plotly colorscale


def tight_image_layout(fig, cbar_title, *, cbar_frac=0.12):
    """
    Plotly image layout with the colorbar hugging the image and all axis/colorbar
    text (titles, tick labels, hover readout) in bold black.

    The image keeps square pixels (y scaleanchored to x), so in a wide container
    Plotly shrinks the x domain; by default it centers the image, leaving a gap
    before a colorbar placed at the figure edge. Instead the plot area ends at
    1 - cbar_frac, the image is pushed against that edge (constraintoward="right")
    and the colorbar starts right there, so any spare width goes to the left.
    """
    title_font = dict(size=18, color="black")
    tick_font = dict(size=14, color="black", weight="bold")
    edge = 1.0 - cbar_frac
    fig.update_layout(
        # automargin grows the margins to fit the axis titles, which a zero
        # figure margin would otherwise clip.
        xaxis=dict(domain=[0.0, edge], constrain="domain", constraintoward="right",
                   automargin=True,
                   title=dict(text="<b>X (px)</b>", font=title_font), tickfont=tick_font),
        yaxis=dict(constrain="domain", automargin=True,
                   title=dict(text="<b>Y (px)</b>", font=title_font), tickfont=tick_font),
        legend=dict(font=dict(color="black", weight="bold")),
        coloraxis_colorbar=dict(
            title=dict(text=f"<b>{cbar_title}</b>", font=title_font),
            tickfont=tick_font,
            x=edge + 0.01, xanchor="left", xpad=0,
            y=0.5, yanchor="middle", lenmode="fraction", len=0.8, thickness=20,
        ),
        hoverlabel=dict(bgcolor="white", font=dict(color="black", weight="bold")),
    )
    return fig


def plot_brightness(
    image_data_cps,
    df,
    img_meta=None,
    show_fits=True,
    plot_brightness_histogram=False,
    normalization=False,
    pix_size_um=0.1,
    cmap='magma',
    *,
    interactive=False,
    dragmode='zoom',                   # 'zoom' (magnifier) or 'pan'
    vmin=None,                         # display contrast floor, in raw pps
    vmax=None,                         # display contrast ceiling, in raw pps
):
    """
    If interactive=False (default): returns a Matplotlib Figure (original behavior).
    If interactive=True: returns a Plotly Figure with box-zoom/pan and crisp vector overlays.

    ``cmap`` may be a colormap name or a Matplotlib ``Colormap`` object (custom
    LUTs included). ``vmin``/``vmax`` clamp the *display* contrast only; hover
    readouts still report the underlying pps values.
    """
    # --- MATPLOTLIB PATH (UNCHANGED DEFAULT) ---
    if not interactive:
        import matplotlib.pyplot as plt
        from matplotlib.colors import LogNorm
        from matplotlib.patches import Circle

        fig_width, fig_height = 5, 5
        scale = fig_width / 5
        fig, ax = plt.subplots(figsize=(fig_width, fig_height))

        # The image is displayed shifted by +1 (so log scaling is safe), so any
        # explicit contrast limits have to be shifted the same way.
        lo = None if vmin is None else vmin + 1
        hi = None if vmax is None else vmax + 1
        if normalization:
            im = ax.imshow(image_data_cps + 1, cmap=cmap, origin='lower',
                           norm=LogNorm(vmin=lo, vmax=hi))
        else:
            im = ax.imshow(image_data_cps + 1, cmap=cmap, origin='lower',
                           vmin=lo, vmax=hi)
        ax.tick_params(axis='both', length=0, labelleft=False, labelright=False,
                       labeltop=False, labelbottom=False)

        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        cbar.ax.tick_params(labelsize=10*scale, labelcolor='black')
        cbar.set_label('pps', fontsize=10*scale, fontweight='bold', color='black')
        for t in cbar.ax.get_yticklabels(which='both'):
            t.set_fontweight('bold')
        if img_meta:
            gain = img_meta.get('gainDAC', 'N/A')
            exposure = img_meta.get('exposure_time_sec', 'N/A')
            cycles = img_meta.get('accumulated_cycles', 'N/A')
        else:
            gain = exposure = cycles = 'N/A'

        if show_fits and df is not None and not df.empty:

            title = acquisition_title(gain, exposure, cycles)
            if title:
                ax.set_title(title, fontweight='bold', color='black', fontsize=12)
            for _, row in df.iterrows():
                x_px = row['x_pix']
                y_px = row['y_pix']
                brightness_kpps = row['brightness_integrated'] / 1000.0
                radius_px = 2 * max(row['sigx_fit'], row['sigy_fit']) / pix_size_um

                circle = Circle((x_px, y_px), radius_px, color='white',
                                fill=False, linewidth=1*scale, alpha=0.7)
                ax.add_patch(circle)

                ax.text(x_px + 7.5, y_px + 7.5, f"{brightness_kpps:.1f} kpps",
                        color='white', fontsize=7*scale, ha='center', va='center')

        plt.tight_layout()
        HWT_aesthetic()
        return fig

    # --- PLOTLY PATH (INTERACTIVE) ---
    import numpy as np

    plotly_scale = _plotly_colorscale(cmap)

    # Approximate LogNorm for image display if requested
    img = image_data_cps.astype(float)
    if normalization:
        eps = max(float(np.percentile(img, 0.01)), 1e-9)
        img_display = np.log10(np.clip(img + 1.0, eps, None))

        def _to_display(v):
            return float(np.log10(max(float(v) + 1.0, eps)))
    else:
        img_display = img
        _to_display = float

    # Contrast limits arrive in raw pps; push them through the same transform
    # as the image so they mean the same thing on a log display.
    zmin = None if vmin is None else _to_display(vmin)
    zmax = None if vmax is None else _to_display(vmax)

    # Base image with stored cps for hover
    fig = px.imshow(
        img_display,
        origin="lower",
        aspect="equal",
        color_continuous_scale=plotly_scale,
        zmin=zmin,
        zmax=zmax,
    )
    # store original cps values for accurate hover information
    img_custom = np.expand_dims(img, axis=-1)
    fig.data[0].customdata = img_custom
    fig.data[0].hovertemplate = (
        "x=%{x:.0f}px<br>y=%{y:.0f}px<br>pps=%{customdata[0]:.1f}<extra></extra>"
    )
    cbar_title_text = "pps" if not normalization else "log10(pps)"
    fig.update_layout(margin=dict(l=0, r=0, t=30, b=0), dragmode=dragmode)
    tight_image_layout(fig, cbar_title_text)

    xs = ys = rs = br = None
    if df is not None and not df.empty:

        gain = df['gainDAC'].iloc[0] if 'gainDAC' in df.columns else None
        exposure = df['exposure_time_sec'].iloc[0] if 'exposure_time_sec' in df.columns else None
        cycles = df['accumulated_cycles'].iloc[0] if 'accumulated_cycles' in df.columns else None
        title = acquisition_title(gain, exposure, cycles)
        if title:
            fig.update_layout(
                title=dict(
                    text=f"<b>{title}</b>",
                    font=dict(color="black", size=16),
                    x=0.5,             # Centers the title
                    xanchor="center"
                )
            )
        xs = df["x_pix"].to_numpy()
        ys = df["y_pix"].to_numpy()
        rs = (2 * np.maximum(df["sigx_fit"].to_numpy(), df["sigy_fit"].to_numpy()) / pix_size_um).astype(float)
        br = (df["brightness_integrated"].to_numpy() / 1000.0).astype(float)

        custom = np.stack([br, df["sigx_fit"].to_numpy(), df["sigy_fit"].to_numpy()], axis=1)
        fig.add_trace(go.Scatter(
            x=xs,
            y=ys,
            mode="markers",
            marker=dict(size=1, opacity=0),
            name="Fits",
            customdata=custom,
            hovertemplate="x=%{x:.2f}px<br>y=%{y:.2f}px<br>brightness=%{customdata[0]:.1f} kpps<br>sigx=%{customdata[1]:.2f}<br>sigy=%{customdata[2]:.2f}<extra></extra>",
            showlegend=False,
        ))

        if show_fits:
            shapes = []
            for x, y, r in zip(xs, ys, rs):
                shapes.append(dict(
                    type="circle",
                    xref="x", yref="y",
                    x0=x - r, x1=x + r,
                    y0=y - r, y1=y + r,
                    line=dict(width=1.5, color="white"),
                    fillcolor="rgba(0,0,0,0)",
                    layer="above",
                ))
            fig.update_layout(shapes=shapes)

            fig.add_trace(go.Scatter(
                x=xs + 7.5, y=ys + 7.5, mode="text",
                text=[f"{v:.1f} kpps" for v in br],
                textfont=dict(color="white", size=10),
                textposition="middle center",
                showlegend=False,
                hoverinfo="skip",
            ))
# Keep pixel coordinates aligned and square pixels
    h, w = img.shape
    fig.update_xaxes(range=[-0.5, w - 0.5], constrain="domain", showgrid=False, zeroline=False)
    fig.update_yaxes(range=[-0.5, h - 0.5], scaleanchor="x", scaleratio=1, showgrid=False, zeroline=False)

    return fig





def fit_brightness_gmm(values, n_components=2, pick="weight", min_weight=0.15):
    """
    Fit a GaussianMixture to 1-D brightness values. Returns (gmm, mu, sigma) for
    the selected component, or (None, None, None) when there are too few points.
    Deterministic (fixed seed), so the same data always gives the same fit.

    pick="weight": the highest-weight component.
    pick="lowest": the dimmest component holding at least `min_weight` of the
        particles, i.e. the single-particle (monomer) peak. Unlike "weight", this
        doesn't jump to the dimer/trimer peak when monomers aren't the majority;
        the weight floor skips a small cluster of dim spurious detections.
    """
    vals = np.asarray(values, dtype=float)
    vals = vals[np.isfinite(vals)]
    if len(vals) <= n_components:
        return None, None, None
    gmm = GaussianMixture(n_components=n_components, random_state=42).fit(vals.reshape(-1, 1))
    means, weights = gmm.means_.flatten(), gmm.weights_
    idx = int(np.argmax(weights))
    if pick == "lowest":
        ok = np.flatnonzero(weights >= min_weight)
        if ok.size:
            idx = int(ok[np.argmin(means[ok])])
    mu = float(means[idx])
    sigma = float(np.sqrt(gmm.covariances_.flatten()[idx]))
    return gmm, mu, sigma


def plot_histogram(df,
                   min_val=None, 
                   max_val=None, 
                   num_bins='auto', 
                   thresholds=None,
                   n_components = 2,
                   pick="weight",
                  ):
    """
    Plots the brightness histogram with a Gaussian fit and optional vertical thresholds.
    
    Args:
        df (pd.DataFrame): DataFrame containing brightness data.
        min_val (float, optional): Minimum brightness value for the histogram.
        max_val (float, optional): Maximum brightness value for the histogram.
        num_bins (int, optional): Number of bins for the histogram.
        thresholds (list, optional): A list of numerical values to plot as vertical lines.
    """
    fig_width, fig_height = 4, 4
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    scale = fig_width / 3

    brightness_vals = df['brightness_integrated'].values

    # Apply min/max filtering if specified
    if min_val is not None and max_val is not None:
        brightness_vals = brightness_vals[(brightness_vals >= min_val) & (brightness_vals <= max_val)]

    # If the filtered data is empty, return an empty figure
    if len(brightness_vals) == 0:
        return fig

    # Use the min/max values to define histogram bin edges
    if num_bins == 'auto':
        bins = 'auto'
    else:
        # Your original integer-based bin logic
        bins = np.linspace(min_val, max_val, int(num_bins))

    counts, edges, _ = ax.hist(brightness_vals, bins=bins, color='#88CCEE', edgecolor='#88CCEE', alpha=0.7)

    # Gaussian fit
    gmm, mu, sigma = fit_brightness_gmm(brightness_vals, n_components, pick=pick)
    if gmm is not None:
        x_fit = np.linspace(edges[0], edges[-1], 500).reshape(-1, 1)
        pdf = np.exp(gmm.score_samples(x_fit))
        bin_width = edges[1] - edges[0]
        y_fit = pdf * len(brightness_vals) * bin_width
        ax.plot(x_fit, y_fit, color='black', linewidth=1, label=f"{n_components}-comp GMM")

        mu_primary, sigma_primary = mu, sigma
        sigma_over_mu = (sigma_primary / mu_primary * 100) if mu_primary != 0 else 0
        n_points = len(brightness_vals)

        ax.set_title(
            f"μ={mu_primary:.2e} ± {sigma_primary:.2e} pps\nσ/μ={sigma_over_mu:.1f}% | n={n_points}",
            fontsize=10 * scale, 
            pad=10
        )

    palette = HWT_aesthetic()
    region_colors = palette[:4]

    # Draw shaded background regions first
    if thresholds:
        all_bounds = [min_val] + sorted(thresholds) + [max_val]
        for i in range(len(all_bounds) - 1):
            ax.axvspan(
                all_bounds[i],
                all_bounds[i + 1],
                color=region_colors[i % len(region_colors)],
                alpha=0.2,
                zorder=0  # optional: send even further back
            )

    # Now draw histogram bars on top
    counts, edges, _ = ax.hist(
        brightness_vals,
        bins=bins,
        color='#88CCEE',
        edgecolor='#88CCEE',
        alpha=0.7,
        zorder=1
    )

    ax.set_xlabel("Brightness (pps)", fontsize=10 * scale)
    ax.set_ylabel("Count", fontsize=10 * scale)
    ax.tick_params(axis='both', labelsize=10 * scale, width=0.75)
    for spine in ax.spines.values():
        spine.set_linewidth(1)

    HWT_aesthetic()
    plt.tight_layout()
    return fig, mu, sigma


def natural_sort_key(s):
    return [int(text) if text.isdigit() else text.lower() for text in re.split(r'(\d+)', s)]


def sort_UCNP_dye_sifs(uploaded_files, signal_ucnp="976", signal_dye="638"):
    ucnp_files = []
    dye_files = []

    for f in uploaded_files:
        fname = f.name
        has_ucnp = signal_ucnp in fname
        has_dye = signal_dye in fname

        if has_ucnp and not has_dye:
            ucnp_files.append(f)
        elif has_dye and not has_ucnp:
            dye_files.append(f)
        elif has_ucnp and has_dye:
            st.warning(f"File contains both excitation numbers → {fname}")
        else:
            st.warning(f"File contains neither excitation number → {fname}")

    return ucnp_files, dye_files


def match_ucnp_dye_files(ucnps, dyes):
    ucnps_sorted = sorted(ucnps, key=lambda f: natural_sort_key(f.name))
    dyes_sorted = sorted(dyes, key=lambda f: natural_sort_key(f.name))

    dye_map = {}
    for f in dyes_sorted:
        m = re.search(r"(\d+)\.sif$", f.name)
        if m:
            dye_map[int(m.group(1))] = f

    pairs = []
    matched_dyes = set()

    for ucnp_file in ucnps_sorted:
        m = re.search(r"(\d+)\.sif$", ucnp_file.name)
        if not m:
            continue
        uidx = int(m.group(1))

        cand = []
        if (uidx + 1) in dye_map and (uidx + 1) not in matched_dyes:
            cand.append(uidx + 1)
        if (uidx - 1) in dye_map and (uidx - 1) not in matched_dyes:
            cand.append(uidx - 1)

        if cand:
            chosen = cand[0]
            pairs.append((ucnp_file, dye_map[chosen]))
            matched_dyes.add(chosen)

    return pairs


def coloc_subplots(ucnp_file, dye_file, df_dict, colocalization_radius=2, show_fits=True, pix_size_um=0.1):
    ucnp_df, ucnp_img = df_dict[ucnp_file.name]
    dye_df, dye_img = df_dict[dye_file.name]

    required_cols = ['x_pix', 'y_pix', 'sigx_fit', 'sigy_fit', 'brightness_integrated']
    ucnp_has_fit = all(col in ucnp_df.columns for col in required_cols)
    dye_has_fit = all(col in dye_df.columns for col in required_cols)

    colocalized_ucnp = np.zeros(len(ucnp_df), dtype=bool) if ucnp_has_fit else None
    colocalized_dye = np.zeros(len(dye_df), dtype=bool) if dye_has_fit else None
    matched_ucnp = set()
    matched_dye = set()
    matched_records = []

    if show_fits and ucnp_has_fit and dye_has_fit:
        for idx_ucnp, row_ucnp in ucnp_df.iterrows():
            x_ucnp, y_ucnp = row_ucnp['x_pix'], row_ucnp['y_pix']
            mask = ~dye_df.index.isin(matched_dye)
            dx = dye_df.loc[mask, 'x_pix'] - x_ucnp
            dy = dye_df.loc[mask, 'y_pix'] - y_ucnp
            distances = np.hypot(dx, dy)

            if distances.min() <= colocalization_radius:
                best_idx = distances.idxmin()
                matched_ucnp.add(idx_ucnp)
                matched_dye.add(best_idx)
                colocalized_ucnp[idx_ucnp] = True
                idx_dye = dye_df.index.get_loc(best_idx)
                colocalized_dye[idx_dye] = True

                matched_records.append({
                    'source_ucnp_file': ucnp_file.name,
                    'source_dye_file': dye_file.name,
                    'ucnp_x': x_ucnp,
                    'ucnp_y': y_ucnp,
                    'ucnp_brightness': row_ucnp['brightness_integrated'],
                    'dye_x': dye_df.loc[best_idx]['x_pix'],
                    'dye_y': dye_df.loc[best_idx]['y_pix'],
                    'dye_brightness': dye_df.loc[best_idx]['brightness_integrated'],
                    'distance': distances[best_idx],
                })

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    ax_u, ax_d = axes

    ax_u.imshow(ucnp_img + 1, cmap='magma', origin='lower', norm=LogNorm())
    ax_d.imshow(dye_img + 1, cmap='magma', origin='lower', norm=LogNorm())

    if show_fits and ucnp_has_fit:
        for is_coloc, (_, row) in zip(colocalized_ucnp, ucnp_df.iterrows()):
            color = 'lime' if is_coloc else 'white'
            radius_px = 4 * max(row['sigx_fit'], row['sigy_fit']) / pix_size_um
            ax_u.add_patch(Circle((row['x_pix'], row['y_pix']), radius_px, edgecolor=color, facecolor='none', lw=1.5))

    if show_fits and dye_has_fit:
        for is_coloc, (_, row) in zip(colocalized_dye, dye_df.iterrows()):
            color = 'lime' if is_coloc else 'white'
            radius_px = 4 * max(row['sigx_fit'], row['sigy_fit']) / pix_size_um
            ax_d.add_patch(Circle((row['x_pix'], row['y_pix']), radius_px, edgecolor=color, facecolor='none', lw=1.5))

    ax_u.set_title(f"UCNP: {ucnp_file.name}")
    ax_d.set_title(f"Dye: {dye_file.name}")

    #st.pyplot(fig)
    st.write(f"UCNP DF shape: {ucnp_df.shape}, dye DF shape: {dye_df.shape}")
    st.write(f"Colocalization radius: {colocalization_radius}")
    st.write(f"UCNP sample coords: {ucnp_df[['x_pix', 'y_pix']].head()}")
    st.write(f"Dye sample coords: {dye_df[['x_pix', 'y_pix']].head()}")
    return pd.DataFrame(matched_records)




def extract_subregion(image, x0, y0, radius_pix):
    x_start = int(max(x0 - radius_pix, 0))
    x_end = int(min(x0 + radius_pix + 1, image.shape[1]))
    y_start = int(max(y0 - radius_pix, 0))
    y_end = int(min(y0 + radius_pix + 1, image.shape[0]))
    return image[y_start:y_end, x_start:x_end], x_start, y_start

def gaussian2d(xy, amp, x0, sigma_x, y0, sigma_y, offset):
    x, y = xy
    return (amp * np.exp(-((x - x0)**2)/(2*sigma_x**2)) *
                 np.exp(-((y - y0)**2)/(2*sigma_y**2)) + offset).ravel()


def detect_peaks(image_cps, threshold=10, signal='UCNP', min_distance=5):
    """Detect candidate emitter centres in a (cropped) cps image.

    This mirrors the peak-detection step of :func:`integrate_sif` so tools that
    do their own per-frame fitting (e.g. the movie brightness tool) can reuse the
    exact same detection behaviour. Returns an ``(N, 2)`` array of ``(row, col)``
    = ``(y, x)`` integer coordinates.
    """
    smoothed_image = gaussian_filter(image_cps, sigma=1)
    threshold_abs = np.mean(smoothed_image) + threshold * np.std(smoothed_image)
    if signal == 'UCNP':
        coords = peak_local_max(
            smoothed_image, min_distance=min_distance, threshold_abs=threshold_abs
        )
    else:
        blobs = blob_log(
            smoothed_image, min_sigma=1, max_sigma=3, num_sigma=5, threshold=5 * threshold
        )
        coords = blobs[:, :2]
    return np.asarray(coords, dtype=float)


def fit_psf_brightness(image_cps, center_x, center_y, *, pix_size_um=0.1,
                       radius_um_fine=0.5, sig_threshold=0.5, sigma_ub=0.5,
                       refine=False, strict=False):
    """Fit a single 2-D Gaussian PSF at a (roughly) known location.

    This is the per-emitter fit extracted from :func:`integrate_sif`, exposed so
    a movie can be fit frame-by-frame at *fixed* positions (kept stable across
    frames so each emitter keeps its identity). The centre is only allowed to
    drift +/- 1 px during the fit.

    Parameters
    ----------
    image_cps : 2-D ndarray
        Single frame in counts-per-second.
    center_x, center_y : float
        Approximate emitter centre in pixels (col, row).
    refine : bool
        If True, re-localise the peak inside the subregion before fitting (as
        ``integrate_sif`` does). Leave False for movies so a blinking-off frame
        does not snap the fit onto a neighbouring noise peak.
    strict : bool
        If True, apply ``integrate_sif``'s rejection filters (brightness range
        and sigma threshold) and return ``None`` on failure. If False (default,
        used for time traces) always return the fitted values plus a ``fit_ok``
        flag, so dark/blinking frames are recorded rather than dropped.

    Returns
    -------
    dict or None
        Fit results, or ``None`` if the fit could not be performed (or was
        rejected in ``strict`` mode).
    """
    radius_pix_fine = max(1, int(radius_um_fine / pix_size_um))

    center_x_refined = float(center_x)
    center_y_refined = float(center_y)
    if refine:
        sub_img, x0_idx, y0_idx = extract_subregion(
            image_cps, center_x, center_y, radius_pix_fine
        )
        if sub_img.size == 0:
            return None
        blurred = gaussian_filter(sub_img, sigma=1)
        local_peak = peak_local_max(blurred, num_peaks=1)
        if local_peak.shape[0] == 0:
            return None
        local_y, local_x = local_peak[0]
        center_x_refined = x0_idx + local_x
        center_y_refined = y0_idx + local_y

    sub_img_fine, x0_idx_fine, y0_idx_fine = extract_subregion(
        image_cps, center_x_refined, center_y_refined, radius_pix_fine
    )
    if sub_img_fine.size == 0 or min(sub_img_fine.shape) < 2:
        return None

    interp_size = 20
    sub_img_interp = zoom(sub_img_fine, interp_size / sub_img_fine.shape[0], order=1)
    H, W = sub_img_interp.shape
    x_indices, y_indices = np.meshgrid(np.arange(W), np.arange(H))
    x_coords = ((x_indices / (W - 1)) * (sub_img_fine.shape[1] - 1) + x0_idx_fine) * pix_size_um
    y_coords = ((y_indices / (H - 1)) * (sub_img_fine.shape[0] - 1) + y0_idx_fine) * pix_size_um
    x_flat = x_coords.ravel()
    y_flat = y_coords.ravel()
    z_flat = sub_img_interp.ravel()

    amp_guess = float(np.max(sub_img_fine))
    offset_guess = float(np.min(sub_img_fine))
    x0_guess = center_x_refined * pix_size_um
    y0_guess = center_y_refined * pix_size_um
    sigma_guess = 0.3
    p0 = [amp_guess, x0_guess, sigma_guess, y0_guess, sigma_guess, offset_guess]

    def residuals(params, x, y, z):
        A, x0, sx, y0, sy, offset = params
        model = A * np.exp(-((x - x0)**2 / (2 * sx**2) + (y - y0)**2 / (2 * sy**2))) + offset
        return model - z

    # Amplitude lower bound must stay < upper bound even for near-dark frames.
    amp_ub = max(2 * amp_guess, amp_guess + 1.0, 2.0)
    lb = [0.0, x0_guess - 1, 0.0, y0_guess - 1, 0.0, 0.0]
    ub = [amp_ub, x0_guess + 1, sigma_ub, y0_guess + 1, sigma_ub, max(offset_guess * 1.2, 1e-6)]

    try:
        res = least_squares(residuals, p0, args=(x_flat, y_flat, z_flat), bounds=(lb, ub))
    except (RuntimeError, ValueError):
        return None

    amp_fit, x0_fit, sigx_fit, y0_fit, sigy_fit, offset_fit = res.x
    brightness_fit = 2 * np.pi * amp_fit * sigx_fit * sigy_fit / pix_size_um**2
    brightness_integrated = float(np.sum(sub_img_fine) - sub_img_fine.size * offset_fit)

    EPS = 1e-3
    sigma_ok = (sigx_fit <= sig_threshold + EPS) and (sigy_fit <= sig_threshold + EPS)
    brightness_ok = 1 <= brightness_integrated <= 1e9
    fit_ok = bool(res.success and sigma_ok and brightness_ok)

    if strict and not fit_ok:
        return None

    return {
        'x_pix': center_x_refined,
        'y_pix': center_y_refined,
        'x_um': x0_fit,
        'y_um': y0_fit,
        'amp_fit': amp_fit,
        'sigx_fit': sigx_fit,
        'sigy_fit': sigy_fit,
        'offset_fit': offset_fit,
        'brightness_fit': brightness_fit,
        'brightness_integrated': brightness_integrated,
        'fit_ok': fit_ok,
    }


# ───────────────────────────────────────────────────────────────────────────
# Step detection for photobleaching traces (Kalafut–Visscher).
#
# A photobleaching trace is a noisy descending staircase: each dye that bleaches
# drops the intensity by roughly one unitary (single-dye) brightness. Kalafut &
# Visscher (Comput. Phys. Commun. 179 (2008) 716) fit a piecewise-constant model
# and add step edges one at a time, keeping a new edge only when it lowers a
# Schwarz/Bayesian Information Criterion (BIC). This is parameter-free: the noise
# level is inferred from the residuals via the BIC, so nothing needs tuning. The
# optional ``penalty`` multiplier scales the BIC complexity term (>1 = fewer,
# more conservative steps; <1 = more steps).
# ───────────────────────────────────────────────────────────────────────────
def _best_two_level_split(y, start, end):
    """Best index to split ``y[start:end]`` into two constant levels.

    Returns ``(split_index, sse_after_split)`` where ``split_index`` is a global
    index into ``y`` (the first sample of the right segment), or ``(None, inf)``
    if the segment is too short to split.
    """
    seg = np.asarray(y[start:end], dtype=float)
    n = seg.size
    if n < 2:
        return None, np.inf
    cs = np.cumsum(seg)
    cs2 = np.cumsum(seg ** 2)
    total, total2 = cs[-1], cs2[-1]
    best_sse = np.inf
    best_i = None
    # i = size of left segment, 1..n-1
    for i in range(1, n):
        left_sum, left2, nl = cs[i - 1], cs2[i - 1], i
        right_sum, right2, nr = total - left_sum, total2 - left2, n - i
        sse_l = left2 - left_sum ** 2 / nl
        sse_r = right2 - right_sum ** 2 / nr
        sse = sse_l + sse_r
        if sse < best_sse:
            best_sse = sse
            best_i = start + i
    return best_i, best_sse


def _piecewise_sse(y, bounds):
    """Total within-segment SSE for segment boundaries ``bounds`` (incl. 0, N)."""
    sse = 0.0
    for a, b in zip(bounds[:-1], bounds[1:]):
        seg = y[a:b]
        if seg.size:
            sse += float(np.sum((seg - seg.mean()) ** 2))
    return sse


def detect_steps_kv(y, penalty=1.0):
    """Kalafut–Visscher step detection on a 1-D signal.

    Parameters
    ----------
    y : array-like
        The signal (e.g. a per-frame brightness trace).
    penalty : float
        Multiplier on the BIC complexity term. 1.0 is the standard KV criterion;
        raise it to demand larger/clearer steps, lower it to be more permissive.

    Returns
    -------
    list[int]
        Segment boundaries including the endpoints, e.g. ``[0, k1, k2, N]``. With
        no detected steps this is ``[0, N]`` (a single plateau).
    """
    y = np.asarray(y, dtype=float)
    y = y[np.isfinite(y)]
    N = y.size
    if N < 4:
        return [0, N]

    def bic(bounds):
        m = len(bounds) - 1                      # number of plateaus
        sse = max(_piecewise_sse(y, bounds), 1e-12)
        n_params = m + 1                         # m plateau means + 1 variance
        return N * np.log(sse / N) + penalty * n_params * np.log(N)

    bounds = [0, N]
    cur_bic = bic(bounds)

    while True:
        best = None  # (candidate_bic, candidate_bounds)
        for a, b in zip(bounds[:-1], bounds[1:]):
            idx, _ = _best_two_level_split(y, a, b)
            if idx is None or idx in bounds:
                continue
            cand = sorted(bounds + [idx])
            cand_bic = bic(cand)
            if best is None or cand_bic < best[0]:
                best = (cand_bic, cand)
        if best is not None and best[0] < cur_bic - 1e-9:
            cur_bic, bounds = best
        else:
            break
    return bounds


def staircase_from_bounds(y, bounds):
    """Build the fitted staircase and per-edge step table from KV ``bounds``.

    Returns ``(levels_per_sample, steps)`` where ``levels_per_sample`` is a
    same-length array giving each sample's plateau mean, and ``steps`` is a list
    of dicts (one per interior boundary) with the boundary sample index, the
    plateau means on each side, and the signed ``drop`` (before − after; positive
    = a downward/bleaching step).
    """
    y = np.asarray(y, dtype=float)
    levels = np.full(y.shape, np.nan, dtype=float)
    means = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        seg = y[a:b]
        m = float(np.nanmean(seg)) if seg.size else np.nan
        levels[a:b] = m
        means.append(m)

    steps = []
    for j in range(1, len(means)):
        before, after = means[j - 1], means[j]
        steps.append({
            "index": int(bounds[j]),
            "level_before": before,
            "level_after": after,
            "drop": before - after,
        })
    return levels, steps


def plot_all_sifs(sif_files, df_dict, colocalization_radius=2, show_fits=True, normalization=None, save_format = 'SVG', univ_minmax=False, cmap = 'grey'):
    required_cols = ['x_pix', 'y_pix', 'sigx_fit', 'sigy_fit', 'brightness_integrated']
    all_matched_pairs = []

    n_files = len(sif_files)
    n_cols = min(4, max(1, n_files))   # between 1 and 4, never more than files
    n_rows = int(np.ceil(n_files / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 4 * n_rows))
    if isinstance(axes, np.ndarray):
        axes = axes.flatten()
    else:
        axes = [axes]    
    # `normalization` arrives as a LogNorm() instance for log scaling, else None.
    # Detect log intent, then build a FRESH norm per subplot below; reusing one
    # Normalize/LogNorm instance across imshow() calls makes matplotlib share its
    # autoscaled vmin/vmax, which silently forces universal scaling. Universal
    # mode instead uses one global vmin/vmax (matching the img+1 used in imshow).
    from matplotlib.colors import LogNorm, Normalize
    is_log = normalization is not None

    g_vmin = g_vmax = None
    if univ_minmax:
        imgs = [df_dict[f.name]["image"] for f in sif_files if f.name in df_dict]
        if imgs:
            g_vmin = float(min(im.min() for im in imgs)) + 1.0
            g_vmax = float(max(im.max() for im in imgs)) + 1.0

    def _make_norm():
        if univ_minmax:
            if is_log:
                return LogNorm(vmin=g_vmin, vmax=g_vmax)
            return Normalize(vmin=g_vmin, vmax=g_vmax)
        # Independent per-subplot scaling.
        return LogNorm() if is_log else None

    for i, sif_file in enumerate(sif_files):
        ax = axes[i]
        sif_name = sif_file.name  
        if sif_name not in df_dict:
            st.warning(f"Warning: Data for {sif_name} not found in df_dict. Skipping.")
            continue

        df = df_dict[sif_name]["df"]
        img = df_dict[sif_name]["image"]
        has_fit = all(col in df.columns for col in required_cols)

        colocalized = np.zeros(len(df), dtype=bool) if has_fit else None

        # Colocalization
        if show_fits and has_fit:
            for idx, row in df.iterrows():
                x, y = row['x_pix'], row['y_pix']
                distances = np.sqrt((df['x_pix'] - x) ** 2 + (df['y_pix'] - y) ** 2)
                distances[idx] = np.inf
                if np.any(distances <= colocalization_radius):
                    colocalized[idx] = True
                    closest_idx = distances.idxmin()
                    all_matched_pairs.append({
                        'x': x, 'y': y, 'brightness': row['brightness_integrated'],
                        'closest_x': df.at[closest_idx, 'x_pix'],
                        'closest_y': df.at[closest_idx, 'y_pix'],
                        'closest_brightness': df.at[closest_idx, 'brightness_integrated'],
                        'distance': distances[closest_idx]
                    })

        im = ax.imshow(img + 1, cmap=cmap, origin='lower', norm=_make_norm())
        # Per-subplot colorbar when scaling is independent; universal mode adds a
        # single shared colorbar after the loop.
        if not univ_minmax:
            plt.colorbar(im, ax=ax, label='pps', fraction=0.046, pad=0.04)


        basename = os.path.basename(sif_name)
        match = re.search(r'(\d+)\.sif$', basename)
        file_number = match.group(1) if match else '?'

        # Overlay fits
        if show_fits and has_fit:
            for is_coloc, (_, row) in zip(colocalized, df.iterrows()):
                color = 'lime' if is_coloc else 'white'
                radius_px = 4 * max(row['sigx_fit'], row['sigy_fit']) / 0.1
                circle = Circle((row['x_pix'], row['y_pix']), radius_px, color=color, fill=False, linewidth=1, alpha=0.7)
                ax.add_patch(circle)
                ax.text(row['x_pix'] + 7.5, row['y_pix'] + 7.5,
                        f"{row['brightness_integrated']/1000:.1f} kpps",
                        color=color, fontsize=7, ha='center', va='center')

        wrapped_basename = "\n".join(textwrap.wrap(basename, width=25))
        ax.set_title(f"Sif {file_number}\n{wrapped_basename}", fontsize = 10)
        ax.axis('off')

    # Turn off unused axes
    for ax in axes[n_files:]:
        ax.axis('off')
    if univ_minmax:
        colorbar_ax = axes[min(n_cols - 1, n_files - 1)]
        im = colorbar_ax.images[0]  # Get the image from that subplot
        plt.colorbar(im, ax=colorbar_ax, label='pps', fraction=0.046, pad=0.04)

    plt.tight_layout()

    # Show the figure
    st.pyplot(fig)

    

    # Download button
    buf = io.BytesIO()
    
    # Save the figure to the binary buffer
    # Use bbox_inches='tight' for better layouts
    fig.savefig(buf, format=save_format, bbox_inches='tight')
    
    # Get the value from the binary buffer
    plot_data = buf.getvalue()
    buf.close()

    # Define the mime type based on the format
    if save_format.lower() == 'svg':
        mime_type = "image/svg+xml"
    elif save_format.lower() == 'tiff':
        mime_type = "image/tiff"
    elif save_format.lower() == 'png':
        mime_type = "image/png"
    elif save_format.lower() == 'jpeg' or save_format.lower() == 'jpg':
        mime_type = "image/jpeg"
    else:
        mime_type = "application/octet-stream" # Default for unknown formats

    today = date.today().strftime('%Y%m%d')
    download_name = f"sif_grid_{today}.{save_format}"
    
    st.download_button(
        label=f"Download all plots as {save_format.upper()}",
        data=plot_data,
        file_name=download_name,
        mime=mime_type
    )

    # Return colocalization results
    if all_matched_pairs:
        return pd.DataFrame(all_matched_pairs)
    return None


# ───────────────────────────────────────────────────────────────────────────
# Spectral calibration helpers (merged from the former Methods.py).
# Used by tools/get_spectra.py to map a particle coordinate onto the
# spectrometer image via the nearest non-collinear calibration grid points.
# Note: the vector-norm helper is named `vec_norm` (not `norm`) to avoid
# shadowing `scipy.stats.norm` imported above.
# ───────────────────────────────────────────────────────────────────────────
def distance(point1, point2):
    return math.sqrt((point1[0] - point2[0])**2 + (point1[1] - point2[1])**2)


def vec_norm(vec):
    return math.sqrt(vec[0]**2 + vec[1]**2)


def express(x, origin, point1, point2):
    """Express ``x`` in terms of the two basis vectors (point1-origin), (point2-origin)."""
    x -= origin
    vec1 = point1 - origin
    vec2 = point2 - origin
    coeffs = np.linalg.solve(np.vstack((vec1, vec2)).T, x)
    return coeffs


def get_image(point, grid, grid_images):
    """Interpolate the spectrometer image position for ``point`` from the three
    nearest, non-collinear calibration grid points."""
    distances = [distance(point, val) for val in grid]
    sorted_ind = np.argsort(distances)
    gridpoints = sorted_ind[:3]

    before = [np.array(grid[gridpoint]) for gridpoint in gridpoints]
    cos_angle = (before[1]-before[0])@(before[2]-before[0])/vec_norm(before[1]-before[0])/vec_norm(before[2]-before[0])

    # avoid collinear points
    k = 3
    while np.abs(cos_angle) > 0.1:
        gridpoints[-1] = sorted_ind[k]
        before = [np.array(grid[gridpoint]) for gridpoint in gridpoints]
        cos_angle = (before[1]-before[0])@(before[2]-before[0])/vec_norm(before[1]-before[0])/vec_norm(before[2]-before[0])
        k += 1

    before = [grid[gridpoint] for gridpoint in gridpoints]
    after = [grid_images[gridpoint] for gridpoint in gridpoints]

    coeffs = express(np.array(point), np.array(before[0]), np.array(before[1]), np.array(before[2]))

    object = np.array(before[0]) + coeffs[0]*(np.array(before[1])-np.array(before[0])) + coeffs[1]*(np.array(before[2])-np.array(before[0]))
    image = np.array(after[0]) + coeffs[0]*(np.array(after[1])-np.array(after[0])) + coeffs[1]*(np.array(after[2])-np.array(after[0]))

    return object, image


def normalize(array):
    return (array - np.min(array)) / (np.max(array) - np.min(array))


def exp(x, a, b, c):
    return a*np.exp(b*x) + c

