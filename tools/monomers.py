# tools/monomers.py
import streamlit as st
import os, io, tempfile, hashlib, re
import pandas as pd
import numpy as np
from matplotlib.colors import LogNorm
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import plotly.express as px
from matplotlib.lines import Line2D

from utils import (plot_brightness, plot_histogram, fit_brightness_gmm, HWT_aesthetic,
                   file_uploader_with_clear, tight_image_layout,
                   particle_peak_values, auto_display_vmax)
from tools.process_files import process_files
from tools import roi as roi_tool
from tools import aperture as aperture_tool
from tools import focus as focus_tool

CATEGORY_ORDER = ["Monomers", "Dimers", "Trimers", "Multimers"]
CATEGORY_COLORS = {
    "Monomers":  "#029E73",  # green
    "Dimers":    "#0173B2",  # blue
    "Trimers":   "#DE8F05",  # orange
    "Multimers": "#D55E00",  # red
}

def thresholds_from_single_brightness(single_ucnp_brightness: float):
    """
    Return brightness thresholds [t1, t2, t3] in pps
    that split Monomers < 2x, 2x<=Dimers<3x, 3x<=Trimers<4x, >=4x Multimers.
    """
    t1 = 2.0 * single_ucnp_brightness
    t2 = 3.0 * single_ucnp_brightness
    t3 = 4.0 * single_ucnp_brightness
    return [t1, t2, t3]

def _hash_file(uploaded_file):
    uploaded_file.seek(0)
    h = hashlib.md5(uploaded_file.read()).hexdigest()
    uploaded_file.seek(0)
    return h


def _normalize_saved_values(values_iterable):
    """
    Accept values that might be either:
      - (display_name, temp_path) tuples (new format), OR
      - plain path strings from older runs (legacy)
    Return a list of (display_name, temp_path) tuples.
    """
    normalized = []
    for v in values_iterable:
        if isinstance(v, (tuple, list)) and len(v) == 2:
            name, path = v
            normalized.append((str(name), str(path)))
        elif isinstance(v, str):
            name = os.path.basename(v)
            normalized.append((name, v))
    return normalized

from matplotlib.patches import Circle
from matplotlib.colors import LogNorm
import matplotlib.pyplot as plt
import numpy as np

# --- Concentration-estimation constants -----------------------------------
# Settled ("2D collection") model. Every particle in the column of solution
# directly above a field of view is assumed to sediment onto the imaging plane,
# so a field of footprint A_fov (the illuminated field-stop area) counts every
# particle in the volume A_fov · h, where h is the solution column height
# (loaded volume ÷ well cross-sectional area). The well diameter cancels out of
# the final conversion; only the FOV footprint and column height matter:
#
#     C_imaged = ppv / (N_A · A_fov · h)          (imaged droplet)
#     C_stock  = C_imaged · dilution
#
# i.e. the per-particle conversion is 1 / (N_A · A_fov · h): the reciprocal of
# the volume of solution sitting directly above one FOV footprint (in moles).
# No calibration slope and no baked-in dilution; all dilution is supplied by
# the caller.
N_AVOGADRO = 6.022e23                     # mol⁻¹
WELL_DIAMETER_UM = 3000.0                 # PDMS well diameter (3 mm)
LOADED_VOLUME_UL = 5.0                    # solution volume loaded into the well


def column_height_um(loaded_volume_ul=LOADED_VOLUME_UL,
                     well_diameter_um=WELL_DIAMETER_UM):
    """
    Solution column height h (µm) = loaded volume ÷ well cross-sectional area.
    e.g. 5 µL in a 3 mm well → A_well = π·(1500 µm)² = 7.07e6 µm² → h ≈ 707 µm.
    """
    a_well_um2 = np.pi * (float(well_diameter_um) / 2.0) ** 2
    if a_well_um2 <= 0:
        return float("nan")
    return (float(loaded_volume_ul) * 1e9) / a_well_um2   # 1 µL = 1e9 µm³


def _format_molarity(molar: float) -> str:
    """Format a molar concentration with a common SI prefix (M, mM, µM, nM)."""
    if not np.isfinite(molar) or molar <= 0:
        return "0 M"
    prefixes = [
        (1.0, "M"), (1e-3, "mM"), (1e-6, "µM"), (1e-9, "nM"),
        (1e-12, "pM"), (1e-15, "fM"), (1e-18, "aM"),
    ]
    for scale, unit in prefixes:
        if molar >= scale:
            return f"{molar / scale:.3g} {unit}"
    return f"{molar / 1e-18:.3g} aM"


_MOLAR_PREFIXES = [
    (1.0, "M"), (1e-3, "mM"), (1e-6, "µM"), (1e-9, "nM"),
    (1e-12, "pM"), (1e-15, "fM"), (1e-18, "aM"),
]


def _format_molarity_pm(molar, err=None):
    """Format 'value ± err unit' with both in the prefix chosen from `molar`."""
    if not np.isfinite(molar) or molar <= 0:
        return "0 M"
    scale, unit = _MOLAR_PREFIXES[-1]
    for sc, u in _MOLAR_PREFIXES:
        if molar >= sc:
            scale, unit = sc, u
            break
    if err and np.isfinite(err) and err > 0:
        return f"{molar / scale:.3g} ± {err / scale:.2g} {unit}"
    return f"{molar / scale:.3g} {unit}"


def _sci_compact(x):
    """Compact scientific string, e.g. 1000 -> '1e3', 20000 -> '2e4'."""
    try:
        mant, exp = f"{float(x):.0e}".split("e")
    except (ValueError, TypeError):
        return str(x)
    return f"{mant}e{int(exp)}"


def parse_filename_params(name):
    """
    Best-effort extraction of acquisition params from a .sif filename, e.g.
    'HWT08_001F_1to1e5_100xOil_976nm1500mA_1.sif'
    -> {'dilution': 1e5, 'objective_mag': 100}.

    Dilution: an 'AtoB' token is read as the ratio B/A (e.g. '1to1e5' -> 1e5,
    '1to10k' -> 1e4); otherwise a standalone token like '1e5' or '10k' is used.
    Numbers may use a 'k' (thousand) or 'M' (million) suffix. Magnification:
    a '<num>x' token not followed by another digit (so '512x512' is ignored).
    Returns keys with None when a field can't be found.
    """
    out = {"dilution": None, "objective_mag": None}
    if not name:
        return out
    stem = os.path.basename(str(name))

    # A number token: plain, scientific (1e5), or with a k/M suffix (10k, 2M).
    # Lowercase 'm' is deliberately excluded so 'milliamp' tokens like
    # '1500mA' are not misread as a million-fold value.
    num = r'\d+(?:\.\d+)?(?:[eE]\d+)?[kKM]?'

    def _to_float(tok):
        mult = 1.0
        if tok[-1] in "kKM":
            mult = 1e3 if tok[-1] in "kK" else 1e6
            tok = tok[:-1]
        return float(tok) * mult

    m = re.search(rf'({num})\s*to\s*({num})', stem)
    if m:
        try:
            a, b = _to_float(m.group(1)), _to_float(m.group(2))
            if a > 0:
                out["dilution"] = b / a
        except ValueError:
            pass
    if out["dilution"] is None:
        m2 = re.search(rf'(\d+(?:\.\d+)?(?:[eE]\d+|[kKM]))', stem)
        if m2:
            try:
                out["dilution"] = _to_float(m2.group(1))
            except ValueError:
                pass

    mm = re.search(r'(\d{1,3})\s*[xX](?![0-9])', stem)
    if mm:
        try:
            out["objective_mag"] = int(mm.group(1))
        except ValueError:
            pass
    return out


def estimate_concentration(ppv, dilution, area_um2,
                           loaded_volume_ul=LOADED_VOLUME_UL,
                           well_diameter_um=WELL_DIAMETER_UM):
    """
    Estimate molarity from the average particles-per-view (ppv) using the
    settled (2D collection) model:

        h        = loaded_volume / well_area         (solution column height)
        C_imaged = ppv / (N_A · A_fov · h)           (imaged droplet)
        C_stock  = C_imaged · dilution

    `area_um2` is A_fov, the illuminated field-stop (aperture) area of the
    imaged field, the true counting footprint, which differs between
    microscopes (MCL 60× vs Nikon 100×). The well diameter cancels from the
    conversion and enters only through the column height h; all dilution is
    supplied by the caller (nothing is baked into a calibration slope).
    """
    h_um = column_height_um(loaded_volume_ul, well_diameter_um)
    # Volume of solution directly above one FOV footprint (µm³ → L).
    v_fov_L = float(area_um2) * h_um * 1e-15 if area_um2 else float("nan")
    if np.isfinite(v_fov_L) and v_fov_L > 0:
        conc_diluted = ppv / (N_AVOGADRO * v_fov_L)        # M (imaged sample)
    else:
        conc_diluted = float("nan")
    molarity = conc_diluted * dilution                     # M (stock)

    return {
        "ppv": ppv,
        "area_um2": float(area_um2) if area_um2 else float("nan"),
        "column_height_um": h_um,
        "conc_diluted_M": conc_diluted,
        "molarity": molarity,
    }


def _fit_circle_lsq(x, y):
    """Algebraic (Kåsa) least-squares circle fit. Returns (cx, cy, r)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    A = np.column_stack([x, y, np.ones_like(x)])
    b = -(x ** 2 + y ** 2)
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    D, E, F = sol
    cx = -D / 2.0
    cy = -E / 2.0
    val = cx * cx + cy * cy - F
    r = float(np.sqrt(val)) if val > 0 else float("nan")
    return float(cx), float(cy), r


# Minimum sharpness of the field-stop edge (see _edge_step in
# fit_aperture_circle). On sample data, real apertures score >= ~0.07 and false
# fits on gradients / particle-dense patches <= ~0.03.
_MIN_EDGE_STEP = 0.05


def fit_aperture_circle(image, pix_size_um=None, min_diameter_um=20.0):
    """
    Fit the circular illuminated aperture (field stop) in a 2D image. Returns
    {cx, cy, r, area_px, fit} in pixels, or None if no plausible disk is found.

    The aperture may be partially occluded (e.g. clipped on the left), so a
    plain area-equivalent radius (√(area/π)) and centroid are biased. Instead we
    fit a circle by least squares to the *arc* of the illuminated boundary, with
    iterative outlier rejection to shed the straight occlusion edge, giving an
    accurate center/radius for the overlay. `area_px` remains the actual
    illuminated pixel count (the true counting area for concentration).

    Robustness for very bright signal or uneven illumination (where Otsu can
    latch onto a bright particle or the bright core and fit a tiny circle):
      - particles are median-filtered out and the threshold sits just above the
        dark surround (so a dim, unevenly lit rim stays inside); a frame whose
        dark-to-lit step is not well above pixel noise has no visible aperture;
      - the fitted circle must cover the ROI center and sit on a sharp
        intensity step (a field stop), not a gradient or particle-dense patch;
      - the component containing the ROI center (image center) is preferred over
        the largest one, so the fit is seeded on the aperture, not a stray blob;
      - fits smaller than `min_diameter_um` (needs `pix_size_um`) are rejected
        (return None) so the caller falls back to the full crop area.
    """
    img = np.asarray(image, dtype=float)
    if img.ndim != 2 or img.size == 0:
        return None
    try:
        from scipy import ndimage
        from skimage.filters import threshold_otsu
    except Exception:
        return None

    # Median first so bright particles don't pull the threshold up.
    sm = ndimage.gaussian_filter(ndimage.median_filter(img, size=9), sigma=2)
    finite = sm[np.isfinite(sm)]
    if finite.size == 0 or float(np.ptp(finite)) == 0:
        return None
    try:
        otsu = float(threshold_otsu(sm))
    except Exception:
        return None

    # Otsu alone can split a non-uniformly lit aperture (bright core vs dim
    # rim) and fit a circle half the true size. Instead threshold just above
    # the dark surround (15% of the way to the typical illuminated level), and
    # require that step to stand well above pixel noise (else no aperture is
    # visible).
    lo = float(np.percentile(finite, 1))
    hi = float(np.median(finite[finite > otsu]))
    noise = 1.4826 * float(np.nanmedian(np.abs(img - ndimage.median_filter(img, size=3))))
    if hi - lo < 8.0 * noise:
        return None
    thr = lo + 0.15 * (hi - lo)

    mask = sm > thr
    if mask.sum() < 0.02 * mask.size:  # need a plausibly disk-sized bright region
        return None

    lbl, n = ndimage.label(mask)
    if n == 0:
        return None

    # Prefer the component covering the ROI center; else the largest one.
    h, w = mask.shape
    center_label = int(lbl[h // 2, w // 2])
    if center_label != 0:
        chosen = center_label
    else:
        sizes = ndimage.sum(np.ones_like(lbl, dtype=float), lbl, index=np.arange(1, n + 1))
        chosen = 1 + int(np.argmax(sizes))
    disk = ndimage.binary_fill_holes(lbl == chosen)
    area_px = float(disk.sum())

    # Minimum radius (px) implied by the minimum FOV diameter.
    min_r_px = 0.0
    if pix_size_um and min_diameter_um:
        min_r_px = (float(min_diameter_um) / 2.0) / float(pix_size_um)

    def _edge_step(res):
        # Median drop in smoothed intensity across the circle (4 px in vs 4 px
        # out), over the part of it inside the frame, as a fraction of the
        # illuminated-to-dark contrast. A field stop is a sharp step; the
        # contour of a gradient or of a particle-dense patch is not.
        t = np.linspace(0, 2 * np.pi, 360, endpoint=False)
        c, s = np.cos(t), np.sin(t)
        xi, yi = res["cx"] + (res["r"] - 4) * c, res["cy"] + (res["r"] - 4) * s
        xo, yo = res["cx"] + (res["r"] + 4) * c, res["cy"] + (res["r"] + 4) * s
        ok = ((xi >= 0) & (xi <= w - 1) & (yi >= 0) & (yi <= h - 1)
              & (xo >= 0) & (xo <= w - 1) & (yo >= 0) & (yo <= h - 1))
        if ok.sum() < 20:
            return 0.0
        vin = ndimage.map_coordinates(sm, [yi[ok], xi[ok]], order=1)
        vout = ndimage.map_coordinates(sm, [yo[ok], xo[ok]], order=1)
        return float(np.median(vin - vout)) / (hi - lo)

    def _valid(res):
        if res is None or res["r"] < min_r_px:
            return False
        # The field stop always covers the ROI center; a circle that doesn't
        # is bleed from a neighbouring channel at the crop edge.
        if np.hypot(res["cx"] - w / 2.0, res["cy"] - h / 2.0) > res["r"]:
            return False
        res["edge"] = _edge_step(res)
        return res["edge"] >= _MIN_EDGE_STEP

    cy0, cx0 = ndimage.center_of_mass(disk)
    fallback = {"cx": float(cx0), "cy": float(cy0),
                "r": float(np.sqrt(area_px / np.pi)), "area_px": area_px, "fit": "area"}

    # Boundary pixels of the illuminated region.
    boundary = disk & ~ndimage.binary_erosion(disk)
    ys, xs = np.nonzero(boundary)
    if xs.size < 8:
        return fallback if _valid(fallback) else None

    # Drop boundary pixels on the image frame (crop edges are not real arc).
    on_frame = (xs <= 0) | (ys <= 0) | (xs >= w - 1) | (ys >= h - 1)
    xf, yf = xs[~on_frame].astype(float), ys[~on_frame].astype(float)
    if xf.size < 8:
        xf, yf = xs.astype(float), ys.astype(float)

    cx, cy, r = _fit_circle_lsq(xf, yf)
    # Iteratively reject the straight occlusion edge (large-residual points).
    for _ in range(8):
        if not np.isfinite(r):
            break
        res = np.abs(np.sqrt((xf - cx) ** 2 + (yf - cy) ** 2) - r)
        med = np.median(res)
        mad = np.median(np.abs(res - med)) + 1e-9
        keep = res < med + 2.0 * 1.4826 * mad
        if keep.sum() < 8 or keep.all():
            break
        xf, yf = xf[keep], yf[keep]
        cx, cy, r = _fit_circle_lsq(xf, yf)

    if not (np.isfinite(cx) and np.isfinite(cy) and np.isfinite(r)) or r <= 0:
        return fallback if _valid(fallback) else None
    result = {"cx": cx, "cy": cy, "r": r, "area_px": area_px, "fit": "circle"}
    return result if _valid(result) else None


def aperture_or_inscribed(image, region, pix_size_um, min_diameter_um=20.0):
    """
    Aperture dict for `image`: the fitted circular field stop, or a circle
    inscribed in the region if the fit fails. Returns None for the 'custom' and
    'all' regions (no single circular aperture, since 'all' is a 4-channel frame) or
    when no image is available.
    """
    if (image is None or getattr(image, "ndim", 0) < 2
            or str(region) in ("custom", "all")):
        return None
    ap = fit_aperture_circle(image, pix_size_um=pix_size_um, min_diameter_um=min_diameter_um)
    if ap is None:
        h_px, w_px = image.shape[:2]
        r_px = min(h_px, w_px) / 2.0
        ap = {"cx": w_px / 2.0, "cy": h_px / 2.0, "r": r_px,
              "area_px": float(np.pi * r_px ** 2), "fit": "inscribed"}
    return ap


def aperture_area_um2(image, region, pix_size_um):
    """
    Illuminated field-stop area (µm²) for `image`, used as the counting area in
    the concentration estimate: the fitted aperture's pixel area × pixel_size²,
    or the full crop area when no single circular aperture applies (the 'custom'
    and 'all' regions). Returns None when no image is available.
    """
    if image is None or getattr(image, "ndim", 0) < 2:
        return None
    ap = aperture_or_inscribed(image, region, pix_size_um)
    if ap is not None:
        return float(ap["area_px"]) * float(pix_size_um) ** 2
    # 'custom' / 'all' region: no circular aperture, so count over the full crop.
    h, w = image.shape[:2]
    return float(h) * float(w) * float(pix_size_um) ** 2


def category_fractions(brightness, bins, labels):
    """Fraction of particles in each of CATEGORY_ORDER, binned exactly as the pie
    (same edges, in-range particles only). None when no particle is in range."""
    cats = pd.cut(pd.Series(np.asarray(brightness, dtype=float)), bins=bins,
                  right=False, include_lowest=True, labels=labels)
    n = int(cats.notna().sum())
    if n == 0:
        return None
    return np.array([(cats == c).sum() / n for c in CATEGORY_ORDER], dtype=float)


def pick_representative_field(processed, mean_count, bins=None, labels=None):
    """
    Field that best represents the whole dataset, scored on both PSF count and
    population makeup:

        score = |n − n̄| / n̄  +  ½·Σ_c |f_c − F_c|

    The first term is the fractional deviation from the average PSF count; the
    second is the total-variation distance between the field's category mix
    (monomers / dimers / trimers / multimers) and the pooled mix shown in the pie,
    i.e. the share of particles that would have to change category to match. Both
    are fractions, so 10% off in count weighs the same as 10% of particles in the
    wrong category. Falls back to count only when no category bins are available.
    Returns (name, info) with the per-field numbers for display.
    """
    names = list(processed.keys())

    def _brightness(nm):
        # A field with no fits has an empty, column-less df.
        df = processed[nm].get("df")
        if df is None or "brightness_integrated" not in df:
            return np.array([])
        return df["brightness_integrated"].to_numpy()

    if bins is not None and labels is not None:
        pooled = category_fractions(
            np.concatenate([_brightness(nm) for nm in names]), bins, labels)
    else:
        pooled = None

    best, best_score, best_info = None, np.inf, {}
    for nm in names:
        n = len(processed[nm]["df"])
        d_count = abs(n - mean_count) / mean_count if mean_count else 0.0
        frac = None
        d_mix = 0.0
        if pooled is not None:
            frac = category_fractions(_brightness(nm), bins, labels)
            # A field with nothing in range can't represent the mix at all.
            d_mix = 0.5 * float(np.abs(frac - pooled).sum()) if frac is not None else 1.0
        score = d_count + d_mix
        if score < best_score:
            best, best_score = nm, score
            best_info = {"n": n, "frac": frac, "pooled": pooled,
                         "d_count": d_count, "d_mix": d_mix}
    return best, best_info


def build_summary_image(image, df, *, pix_size_um, cmap, normalization,
                        single_ucnp_brightness, aperture,
                        annotation_lines, title=None,
                        show_psf_fits=False, show_brightness_fits=False,
                        vmax=None):
    """
    Build a compact summary figure for the field whose PSF count is closest to
    the average: the region image titled with the raw filename, a 'pps'
    colorbar, the fitted aperture circle (if any), the given annotation lines
    (concentration first), and optional PSF-fit / brightness overlays.
    `vmax` (pps) caps the linear color scale; ignored for log scaling.
    """
    import textwrap

    # High DPI so text/annotations render crisp (not pixelated) in the export
    # and in the Streamlit preview.
    fig, ax = plt.subplots(figsize=(3.4, 3.4), dpi=300)

    norm = LogNorm() if normalization else None
    # The image is drawn +1 (keeps LogNorm off zero), so shift the cap to match.
    lin_vmax = vmax + 1 if (vmax is not None and not normalization) else None
    im = ax.imshow(np.asarray(image, dtype=float) + 1, cmap=cmap, norm=norm,
                   vmax=lin_vmax, origin='lower', interpolation='bilinear')
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        wrapped = "\n".join(textwrap.wrap(str(title), width=30)) or str(title)
        ax.set_title(wrapped, fontsize=9)
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('pps', fontsize=10)
    # Size BOTH major and minor tick labels (log colorbars label minor ticks
    # like 2×10⁴ too, which otherwise render at the default larger size).
    cbar.ax.tick_params(which='both', labelsize=9)

    if single_ucnp_brightness is None:
        single_ucnp_brightness = float(np.mean(image))
    t1, t2, t3 = thresholds_from_single_brightness(single_ucnp_brightness)

    # Aperture / inscribed circle.
    if aperture is not None:
        ax.add_patch(Circle((aperture['cx'], aperture['cy']), aperture['r'],
                             fill=False, color='cyan', lw=1.5, ls='--', alpha=0.95))

    # Per-PSF overlays.
    if (show_psf_fits or show_brightness_fits) and df is not None and not df.empty:
        for _, row in df.iterrows():
            x, y = row['x_pix'], row['y_pix']
            b = row['brightness_integrated']
            cat = ("Monomers" if b < t1 else "Dimers" if b < t2
                   else "Trimers" if b < t3 else "Multimers")
            if show_psf_fits:
                rr = 3 * max(row['sigx_fit'], row['sigy_fit']) / pix_size_um
                ax.add_patch(Circle((x, y), rr, fill=False,
                                    color=CATEGORY_COLORS[cat], lw=1.0, alpha=0.9))
            if show_brightness_fits:
                ax.text(x + 7.5, y + 7.5, f"{b / 1000:.1f} kpps",
                        color='white', fontsize=5, ha='center', va='center')
        if show_psf_fits:
            legend_elements = [Line2D([0], [0], color=CATEGORY_COLORS[c], lw=2, label=c)
                               for c in CATEGORY_ORDER]
            ax.legend(handles=legend_elements, loc='upper right', fontsize=6,
                      frameon=False, labelcolor='white')

    # Annotation block (top-left), concentration first.
    if annotation_lines:
        ax.text(0.03, 0.97, "\n".join(annotation_lines), transform=ax.transAxes,
                color='white', fontsize=10.5, va='top', ha='left', linespacing=1.3,
                bbox=dict(boxstyle='round', facecolor='black', alpha=0.55, edgecolor='none'))

    plt.tight_layout()
    return fig


def plot_monomer_brightness(
    image_data_cps,
    df,
    show_fits=True,
    plot_brightness_histogram=False,
    normalization=False,
    pix_size_um=0.1,
    cmap='plasma',
    single_ucnp_brightness=None,
    *,
    interactive=False,
    dragmode='zoom',
    vmax=None,
):
    """
    Plot brightness map and overlay Gaussian-fit circles colored by brightness category.
    If interactive=True returns a Plotly figure; otherwise Matplotlib.
    `vmax` (pps) caps the linear color scale; ignored for log scaling.
    """
    if not interactive:
        fig_width, fig_height = 5, 5
        scale = fig_width / 5
        fig, ax = plt.subplots(figsize=(fig_width, fig_height))

        norm = LogNorm() if normalization else None
        lin_vmax = vmax + 1 if (vmax is not None and not normalization) else None
        im = ax.imshow(image_data_cps + 1, cmap=cmap, norm=norm, vmax=lin_vmax, origin='lower')
        ax.tick_params(axis='both', length=0,
                       labelleft=False, labelright=False,
                       labeltop=False, labelbottom=False)

        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=10 * scale)
        cbar.set_label('pps', fontsize=10 * scale)

        if single_ucnp_brightness is None:
            single_ucnp_brightness = float(np.mean(image_data_cps))

        t1, t2, t3 = thresholds_from_single_brightness(single_ucnp_brightness)

        if show_fits:
            for _, row in df.iterrows():
                x_px = row['x_pix']
                y_px = row['y_pix']
                brightness_pps = row['brightness_integrated']
                brightness_kpps = brightness_pps / 1000.0

                radius_px = 3 * max(row['sigx_fit'], row['sigy_fit']) / pix_size_um

                if brightness_pps < t1:
                    cat = "Monomers"
                elif brightness_pps < t2:
                    cat = "Dimers"
                elif brightness_pps < t3:
                    cat = "Trimers"
                else:
                    cat = "Multimers"

                circle_color = CATEGORY_COLORS[cat]
                circle = Circle((x_px, y_px), radius_px,
                                color=circle_color, fill=False,
                                linewidth=1.25 * scale, alpha=0.95)
                ax.add_patch(circle)

                ax.text(x_px + 7.5, y_px + 7.5,
                        f"{brightness_kpps:.1f} kpps",
                        color='white', fontsize=7 * scale,
                        ha='center', va='center')

            legend_elements = [
                Line2D([0], [0], color=CATEGORY_COLORS["Monomers"], lw=2, label="Monomers"),
                Line2D([0], [0], color=CATEGORY_COLORS["Dimers"],   lw=2, label="Dimers"),
                Line2D([0], [0], color=CATEGORY_COLORS["Trimers"],  lw=2, label="Trimers"),
                Line2D([0], [0], color=CATEGORY_COLORS["Multimers"],lw=2, label="Multimers"),
            ]
            ax.legend(handles=legend_elements, loc="upper right", fontsize=8, frameon=False, labelcolor='white')

        plt.tight_layout()
        HWT_aesthetic()
        return fig

    # --- Interactive Plotly path ---
    import plotly.express as px
    import plotly.graph_objects as go
    import numpy as np

    if single_ucnp_brightness is None:
        single_ucnp_brightness = float(np.mean(image_data_cps))
    t1, t2, t3 = thresholds_from_single_brightness(single_ucnp_brightness)

    cmap_map = {
        "magma": "Magma", "viridis": "Viridis", "plasma": "Plasma",
        "hot": "Hot", "gray": "Gray", "hsv": "HSV", "cividis": "Cividis", "inferno": "Inferno"
    }
    plotly_scale = cmap_map.get(cmap, "plasma")

    img = image_data_cps.astype(float)
    if normalization:
        eps = max(float(np.percentile(img, 0.01)), 1e-9)
        img_display = np.log10(np.clip(img + 1.0, eps, None))
    else:
        img_display = img

    zrange = {}
    if vmax is not None and not normalization:
        zrange = dict(zmin=float(np.nanmin(img_display)), zmax=float(vmax))
    fig = px.imshow(img_display, origin="lower", aspect="equal",
                    color_continuous_scale=plotly_scale, **zrange)
    img_custom = np.expand_dims(img, axis=-1)
    fig.data[0].customdata = img_custom
    fig.data[0].hovertemplate = (
        "x=%{x:.0f}px<br>y=%{y:.0f}px<br>pps=%{customdata[0]:.1f}<extra></extra>"
    )
    fig.update_layout(margin=dict(l=0, r=0, t=30, b=0), dragmode=dragmode)
    tight_image_layout(fig, "pps" if not normalization else "log10(pps)")

    if df is not None and not df.empty:
        xs = df['x_pix'].to_numpy()
        ys = df['y_pix'].to_numpy()
        rs = (3 * np.maximum(df['sigx_fit'].to_numpy(), df['sigy_fit'].to_numpy()) / pix_size_um).astype(float)
        br = df['brightness_integrated'].to_numpy()
        br_k = (br / 1000.0).astype(float)
        cats = np.where(br < t1, 'Monomers', np.where(br < t2, 'Dimers', np.where(br < t3, 'Trimers', 'Multimers')))
        colors = [CATEGORY_COLORS[c] for c in cats]

        custom = np.stack([br_k, cats], axis=1)
        fig.add_trace(go.Scatter(
            x=xs,
            y=ys,
            mode='markers',
            marker=dict(size=1, opacity=0),
            name='Fits',
            customdata=custom,
            hovertemplate="x=%{x:.2f}px<br>y=%{y:.2f}px<br>brightness=%{customdata[0]:.1f} kpps<br>%{customdata[1]}<extra></extra>",
            showlegend=False,
        ))

        if show_fits:
            shapes=[]
            for x,y,r,c in zip(xs,ys,rs,colors):
                shapes.append(dict(type='circle', xref='x', yref='y', x0=x-r, x1=x+r, y0=y-r, y1=y+r,
                                   line=dict(width=1.5, color=c), fillcolor='rgba(0,0,0,0)', layer='above'))
            fig.update_layout(shapes=shapes)

            fig.add_trace(go.Scatter(
                x=xs + 7.5,
                y=ys + 7.5,
                mode='text',
                text=[f"{v:.1f} kpps" for v in br_k],
                textfont=dict(color='white', size=10),
                textposition='middle center',
                showlegend=False,
                hoverinfo='skip',
            ))

            for cat in CATEGORY_ORDER:
                fig.add_trace(go.Scatter(x=[None], y=[None], mode='markers',
                                         marker=dict(color=CATEGORY_COLORS[cat], size=10),
                                         name=cat))

    h, w = img.shape
    fig.update_xaxes(range=[-0.5, w - 0.5], constrain='domain', showgrid=False, zeroline=False)
    fig.update_yaxes(range=[-0.5, h - 0.5], scaleanchor='x', scaleratio=1, showgrid=False, zeroline=False)
    return fig


@st.cache_data(show_spinner=False)
def _process_files_cached(saved_records, region, threshold, signal, pix_size_um=0.1, sig_threshold=0.3, min_distance=5, roi=None,
                          circle=None, threshold_roi=None):
    class _FakeUpload:
        def __init__(self, name, path):
            self.name = name
            self._path = path
        def getbuffer(self):
            with open(self._path, "rb") as f:
                return memoryview(f.read())

    uploads = [_FakeUpload(name, path) for (name, path) in saved_records]
    pf = getattr(process_files, "__wrapped__", None)
    if pf is None:
        raise RuntimeError("process_files.__wrapped__ not found; cannot bypass Streamlit cache.")

    # FORWARD the parameters to process_files.__wrapped__
    processed_data, combined_df = pf(
        uploads,
        region=region,
        threshold=threshold,
        signal=signal,
        pix_size_um=pix_size_um,
        sig_threshold=sig_threshold,
        min_distance=min_distance,
        roi=roi,
        threshold_roi=threshold_roi,
    )
    # A fitted aperture is round but the crop is its bounding box: drop what
    # was detected in the corners (the dispersed channel reaches into one).
    if circle is not None:
        processed_data, combined_df = aperture_tool.keep_inside(processed_data, circle)
    return processed_data, combined_df


@st.cache_data(show_spinner=False)
def _locate_aperture_cached(saved_records):
    """Where the aperture sits on these files (see tools/aperture.py)."""
    frames = []
    for _name, path in saved_records:
        try:
            frames.append(roi_tool.read_sif_raw_from_path(path))
        except Exception:
            continue  # unreadable here means process_files reports it too
    return aperture_tool.locate(frames)


def run():

    # Sidebar params are keyed widgets. Streamlit garbage-collects a keyed
    # widget's session_state entry on any run where the widget isn't rendered
    # (e.g. after clearing all files, when the param widgets disappear), which
    # would reset them to defaults on the next upload. Seed defaults once, then
    # "touch" each key every run so it survives even when not rendered. Widgets
    # below omit inline value=/index= and read their current value from here.
    _MONO_DEFAULTS = {
        "mono_microscope": "MCL",
        "mono_threshold": 1,
        "mono_signal": "UCNP",
        "mono_min_distance": 5,
        "mono_region_label": "Blue",
        "mono_nikon_region": aperture_tool.FIT_APERTURE,
        "mono_use_roi": False,
        "mono_objective_mag": 60,
        "mono_dilution": "1E3",
        "mono_estimate_conc": False,
        "mono_show_fits": True,
        "mono_normalization": False,
        "mono_vis_pct": 90.0,
        "mono_save_format": "svg",
        "mono_gen_summary": True,
        "mono_summ_conc": True,
        "mono_summ_ppv": True,
        "mono_summ_dil": True,
        "mono_summ_scope": True,
        "mono_summ_monomer": False,
        "mono_summ_pct_val": 0.0,
        "mono_summ_psf": False,
        "mono_summ_bright": False,
        "mono_num_bins": 50,
        "mono_autodetect": True,
    }
    for _k, _v in _MONO_DEFAULTS.items():
        if _k not in st.session_state:
            st.session_state[_k] = _v
        else:
            st.session_state[_k] = st.session_state[_k]  # touch to survive GC

    # Persistent state
    if "saved_files" not in st.session_state:
        # key -> (display_name, temp_path)  (legacy may be plain path str)
        st.session_state.saved_files = {}
    if "processed" not in st.session_state:
        st.session_state.processed = None  # (processed_data, combined_df)
    if "selected_file_name" not in st.session_state:
        st.session_state.selected_file_name = None
    normalized_records = []
    display_vmax = None   # linear display cap (pps); None = auto range / log scaling
    selected_file_name = st.session_state.get("selected_file_name")
    threshold = None
    signal = None
    region = None
    # Nikon only: where the aperture is on these files, and the region fitted
    # to it (None = the fixed corner is in use).
    aperture_info = None
    aperture_fit = None

    with st.sidebar:
        uploaded_files = file_uploader_with_clear(
            "Upload .sif file", key="monomers_uploads", type=["sif"], accept_multiple_files=True
        )

        # --- SYNC PHASE: make session match current uploader selection ---
        prev_keys = set(st.session_state.saved_files.keys())
        changed = False

        # 1) Add new uploads
        current_keys = set()
        if uploaded_files:
            for f in uploaded_files:
                key = f"{f.name}:{_hash_file(f)}"
                current_keys.add(key)
                if key not in st.session_state.saved_files:
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".sif") as tmp:
                        tmp.write(f.getbuffer())
                        st.session_state.saved_files[key] = (f.name, tmp.name)
                    changed = True

        # 2) Remove files no longer present in the uploader
        #    (also clean up their temp files)
        stale_keys = [k for k in st.session_state.saved_files.keys() if k not in current_keys]
        for k in stale_keys:
            val = st.session_state.saved_files[k]
            name, path = (val if isinstance(val, (tuple, list)) and len(val) == 2 else (os.path.basename(val), val))
            try:
                if os.path.exists(path):
                    os.remove(path)
            except Exception:
                pass
            del st.session_state.saved_files[k]
            changed = True

        # 3) If the set of saved files changed (added/removed), invalidate results
        if changed or (set(st.session_state.saved_files.keys()) != prev_keys):
            st.session_state.processed = None
            # Drop the fitted single-particle brightness so it is re-fit from
            # the new data (the widget falls back to mean(brightness) when this
            # is None). Otherwise a value fit on the previous session's files
            # would carry over and skew the category thresholds.
            st.session_state["single_ucnp_brightness"] = None
            # If selected file no longer exists, clear selection
            current_names = [v[0] if isinstance(v, (tuple, list)) else os.path.basename(v)
                             for v in st.session_state.saved_files.values()]
            if st.session_state.selected_file_name not in current_names:
                st.session_state.selected_file_name = None


        # --- UI to select file & params (based on synced saved_files) ---
        current_values = list(st.session_state.saved_files.values())
        normalized_records = _normalize_saved_values(current_values)
        file_options = [display for (display, _) in normalized_records]

        if file_options:
            default_index = 0
            if st.session_state.selected_file_name in file_options:
                default_index = file_options.index(st.session_state.selected_file_name)
            selected_file_name = st.selectbox(
                "Select sif to display:", options=file_options, index=default_index
            )
            st.session_state.selected_file_name = selected_file_name

            # --- Auto-detect params from the filename -------------------------
            # e.g. 'HWT08_001F_1to1e5_100xOil_..._1.sif' -> dilution 1e5, 100×.
            # Apply only when the selected file changes so manual edits aren't
            # clobbered on every rerun; gated by a toggle (persisted).
            autodetect = st.checkbox(
                "Auto-detect dilution / magnification from filename",
                key="mono_autodetect",
            )
            detected = parse_filename_params(selected_file_name)
            if (autodetect and selected_file_name
                    and st.session_state.get("_mono_autofile") != selected_file_name):
                st.session_state["_mono_autofile"] = selected_file_name
                if detected.get("dilution") is not None:
                    st.session_state["mono_dilution"] = _sci_compact(detected["dilution"])
                if detected.get("objective_mag") is not None:
                    st.session_state["mono_objective_mag"] = int(detected["objective_mag"])
            if autodetect:
                bits = []
                if detected.get("objective_mag"):
                    bits.append(f"{detected['objective_mag']}×")
                if detected.get("dilution"):
                    bits.append(f"dilution {_sci_compact(detected['dilution'])}")
                st.caption("Detected: " + " · ".join(bits) if bits
                           else "No dilution/magnification found in filename.")

            microscope = st.selectbox(
                "Microscope",
                options=["MCL", "Nikon "],
                help="Microscope used to acquire the images. MCL is a 60× "
                     "scope, Nikon a 100× scope; the choice sets the objective "
                     "magnification and pixel size below, and therefore the "
                     "field of view used for the concentration estimate.",
                key="mono_microscope",
            )
            # Bind the objective magnification to the microscope (MCL 60×,
            # Nikon 100×). Update only when the microscope selection changes, so
            # a manual edit isn't clobbered on every rerun.
            if st.session_state.get("_mono_scope") != microscope:
                st.session_state["_mono_scope"] = microscope
                st.session_state["mono_objective_mag"] = (
                    60 if microscope == "MCL" else 100
                )

            # Parameters (kept to preserve existing UI)
            threshold = st.number_input(
                                        "Threshold", min_value=1,
                                        help=("Stringency of fit, higher value is more selective:\n"
                                              "- UCNP signal sets absolute peak cut off\n"
                                              "- Dye signal sets sensitivity of blob detection"),
                                        key="mono_threshold",
                                        )

            signal = st.selectbox(
                                    "Signal", options=["UCNP", "dye"],
                                    help=("Changes detection method:\n"
                                          "- UCNP for high SNR (sklearn peakfinder)\n"
                                          "- dye for low SNR (sklearn blob detection)"),
                                    key="mono_signal",
                                    )

            min_distance = st.number_input(
                "Min distance between PSFs (px)",
                min_value=1, step=1,
                help=("Minimum separation between two detected PSF centres. "
                      "Peaks closer than this are merged into one, so raising it "
                      "suppresses double-counting of overlapping/adjacent spots."),
                key="mono_min_distance",
            )
            if microscope == "MCL":
                diagram = """ Splits sif into quadrants (256x256 px):
                                ┌─┬─┐
                                │ 1 │ 2 │
                                ├─┼─┤
                                │ 3 │ 4 │
                                └─┴─┘
                                Blue=1, Green=2, Red=3, NIR=4
                                """
                # Display channel names; map to underlying quadrant regions.
                mcl_region_map = {"Blue": "1", "Green": "2", "Red": "3", "NIR": "4", "all": "all"}
                region_label = st.selectbox(
                    "Region", options=["Blue", "Green", "Red", "NIR", "all"], help=diagram,
                    key="mono_region_label",
                )
                region = mcl_region_map[region_label]
            else:
                # Nikon / Mr Beam: one imaging aperture, no quadrants. Its
                # position drifts between sessions, so by default it is found
                # on the data; "Mr Beam" is the old fixed crop, kept as the
                # fallback.
                region = "Mr Beam"
                st.selectbox(
                    "Region", options=aperture_tool.REGION_MODES,
                    help=aperture_tool.REGION_HELP, key="mono_nikon_region",
                )

            use_custom_roi = st.checkbox(
                "Custom region (draw ROI)",
                help="Restrict detection to a rectangle you draw on the selected "
                     "file (shown in the main panel); overrides the Region above. "
                     "The ROI coordinates are saved into the exported CSV.",
                key="mono_use_roi",
            )
            st.session_state["monomers_use_roi"] = use_custom_roi

            # --- Acquisition & sample metadata (used for concentration estimation) ---
            objective_mag = st.number_input(
                "Objective magnification",
                min_value=1, step=1,
                help="Objective magnification used during acquisition.",
                key="mono_objective_mag",
            )
            # Pixel size is derived from the microscope (+ magnification), not
            # entered manually.
            if microscope == "MCL":
                pix_size_um = 0.1011
                pix_help = "Based on LJ measurement in Blue Channel (Spring 2026)."
            else:  # Nikon / Mr Beam
                pix_size_um = 0.107 * 100.0 / float(objective_mag)
                pix_help = (
                    "Nikon: 0.107 µm at 100×; scales as 0.107 × 100 / magnification "
                    f"= {pix_size_um:.4f} µm at {objective_mag}×."
                )
            st.number_input(
                "Pixel size (µm)",
                value=float(pix_size_um), format="%.4f", disabled=True,
                help=pix_help,
            )
            dilution_str = st.text_input(
                "Dilution",
                help="Sample dilution factor (scientific notation accepted, e.g. 1E3).",
                key="mono_dilution",
            )
            try:
                dilution = float(dilution_str)
            except ValueError:
                st.warning("Enter a valid dilution (e.g. 1E3).")
                dilution = None

            estimate_conc = True

            st.session_state["objective_mag"] = objective_mag
            st.session_state["microscope"] = microscope
            st.session_state["dilution"] = dilution
            st.session_state["pix_size_um"] = pix_size_um
            st.session_state["estimate_conc"] = estimate_conc

            cmap_options = ["gray", "viridis", "magma", "hot",  "hsv"]
            current_cmap = st.session_state.get("monomers_cmap", "gray")
            try:
                default_cmap_index = cmap_options.index(current_cmap)
            except ValueError:
                default_cmap_index = cmap_options.index("gray")
            cmap = st.selectbox("Colormap", options=cmap_options, index=default_cmap_index)
            st.session_state["monomers_cmap"] = cmap
            show_fits = st.checkbox("Show fits", key="mono_show_fits")
            normalization = st.checkbox("Log Image Scaling", key="mono_normalization")
            # Linear display-range controls; filled in once the files are processed.
            scale_box = st.container()
            save_format = st.selectbox(
                "Download format", ["svg", "png", "jpeg"], key="mono_save_format"
            ).lower()

            st.checkbox(
                "Generate summary image", key="mono_gen_summary",
                help="Build a downloadable TIFF of the most representative field: "
                     "closest to the dataset on both PSF count and population mix "
                     "(% monomers / dimers / trimers / multimers). Choose which fields "
                     "to include next to the preview.",
            )

            # Process automatically. _process_files_cached is @st.cache_data keyed on
            # (saved_records, region, threshold, signal, pix_size_um), so tuning any of
            # these re-runs analysis, while display-only params (cmap, bins, brightness
            # range) hit the cache and re-render instantly, so no "Process" button is needed.
            saved_records = tuple(normalized_records)
            # Custom ROI (drawn in the main panel on a prior rerun) overrides the
            # region. If enabled but not yet drawn, hold off until it exists.
            custom_roi = (st.session_state.get("monomers_roi")
                          if use_custom_roi else None)
            # Nikon: locate the aperture on all the files together and analyse
            # inside it. A drawn custom ROI takes over from it.
            if microscope != "MCL" and not use_custom_roi:
                with st.spinner("Locating aperture..."):
                    aperture_info = _locate_aperture_cached(saved_records)
                aperture_fit = aperture_tool.region_for(
                    aperture_info, st.session_state["mono_nikon_region"])
            fit = aperture_fit or {}
            if use_custom_roi and custom_roi is None:
                st.session_state.processed = None
            else:
                with st.spinner("Processing..."):
                    processed_data, combined_df = _process_files_cached(
                        saved_records,
                        region=region,
                        threshold=threshold,
                        signal=signal,
                        pix_size_um=pix_size_um,
                        min_distance=min_distance,
                        roi=custom_roi if use_custom_roi else fit.get("roi"),
                        circle=fit.get("circle"),
                        threshold_roi=fit.get("threshold_roi"),
                    )
                st.session_state.processed = (processed_data, combined_df)

            # Linear scaling: cap the color range at the brightness that keeps the
            # chosen share of fitted particles in range (default 90%), so a few very
            # bright multimers don't wash everything else out. Re-seeds whenever the
            # data or percentage change; a typed value sticks until then.
            if not normalization and st.session_state.get("processed"):
                with scale_box:
                    vis_pct = st.number_input(
                        "Particles in display range (%)",
                        min_value=50.0, max_value=100.0, step=5.0, format="%.0f",
                        key="mono_vis_pct",
                        help="Sets the linear display max to the brightness of this "
                             "percentile of fitted particles (peak pixel, pooled over all "
                             "files). The brightest remainder saturate; 100% = no clipping.",
                    )
                    vmax_auto = auto_display_vmax(st.session_state.processed[0], vis_pct)
                    combined_df_empty = st.session_state.processed[1].empty
                    if vmax_auto is not None:
                        if (st.session_state.get("_mono_vmax_auto") != vmax_auto
                                or "mono_vmax" not in st.session_state):
                            st.session_state["_mono_vmax_auto"] = vmax_auto
                            st.session_state["mono_vmax"] = vmax_auto
                        display_vmax = st.number_input(
                            "Display max (pps)", min_value=0.0, format="%.4g",
                            key="mono_vmax",
                            help=(f"Auto: {vmax_auto:.4g} pps ({vis_pct:.0f}% of particles "
                                  "in range)" if not combined_df_empty else
                                  f"Auto: {vmax_auto:.4g} pps (brightest pixel; no "
                                  "particles fit)")
                                 + ". Edit to override; resets when data or the "
                                 "percentage change.",
                        )

        else:
            st.session_state.selected_file_name = None
            st.session_state.processed = None

    # CUSTOM ROI: draw on the selected file (main panel) and stash for the next
    # rerun's processing. One ROI is applied to every file.
    active_roi = None
    if st.session_state.get("monomers_use_roi") and file_options:
        st.subheader("Custom region")
        sel_name = st.session_state.get("selected_file_name") or file_options[0]
        sel_path = next((p for (d, p) in normalized_records if d == sel_name), None)
        ref_img = roi_tool.read_sif_raw_from_path(sel_path) if sel_path else None
        if ref_img is None:
            st.warning("Could not read the selected file to draw an ROI.")
        else:
            active_roi = roi_tool.draw_roi(
                ref_img, key="monomers_roi_canvas",
                cmap=st.session_state.get("monomers_cmap", "plasma"),
                log=st.session_state.get("mono_normalization", False),
            )
            st.session_state["monomers_roi"] = active_roi
            if active_roi is None:
                st.info("Draw a rectangle above to run the analysis inside it.")

    # REGION CHECK (Nikon): where the aperture was found, what is analysed, and
    # a picture of all the files summed to check it against.
    aperture_roi = aperture_fit["roi"] if aperture_fit else None
    stack_aperture = aperture_fit["aperture"] if aperture_fit else None
    if aperture_info is not None:
        aperture_tool.render_region_check(
            aperture_info, st.session_state["mono_nikon_region"],
            pix_size_um=st.session_state.get("pix_size_um"),
            processed=(st.session_state.processed[0]
                       if st.session_state.get("processed") else None),
            fit=aperture_fit, key="monomers_region_check",
            fallback_hint="If it cuts particles off, tick **Custom region** "
                          "and draw one.",
        )

    # DISPLAY
    if not st.session_state.get("processed"):
        st.info("Upload one or more .sif files in the sidebar to begin.")

    if st.session_state.get("processed"):
        processed_data, combined_df = st.session_state.processed
        # Focus check: frames with wider PSFs than the rest of the upload.
        # Ignored frames stay viewable but leave the brightness histogram,
        # the per-file counts and the concentration estimate.
        ignored_frames = focus_tool.focus_check(
            focus_tool.frames_of(processed_data), key="mono_focus",
            ignore_help="Leaves their PSFs out of the histogram, population "
                        "breakdown, PSF counts, concentration and CSV. The "
                        "frames can still be viewed.",
        )
        kept_data = focus_tool.keep(processed_data, ignored_frames)
        combined_df = focus_tool.drop_rows(combined_df, ignored_frames, "file_stem")
        # x_pix / y_pix are relative to the crop, so the CSV records where the
        # crop was: the drawn ROI, or the box around the fitted aperture.
        roi_tool.stamp_roi(combined_df, active_roi if active_roi is not None else aperture_roi)
        if stack_aperture is not None:
            aperture_tool.stamp(combined_df, aperture_info["ap"])
        if combined_df is not None and not combined_df.empty:
            st.download_button(
                "Download data (CSV)",
                combined_df.to_csv(index=False).encode("utf-8"),
                file_name="monomers_compiled.csv",
                mime="text/csv",
                key="monomers_csv",
            )
        selected_file_name = st.session_state.get("selected_file_name")
        if not selected_file_name and processed_data:
            selected_file_name = next(iter(processed_data.keys()))
            st.session_state.selected_file_name = selected_file_name

        data_to_plot = processed_data.get(selected_file_name) if selected_file_name else None
        df_selected = data_to_plot.get("df") if data_to_plot else None
        image_data_cps = data_to_plot.get("image") if data_to_plot else None

        microscope = st.session_state.get("microscope", "MCL")
        pix = float(st.session_state.get("pix_size_um", 0.107))

        # Both MCL and Nikon image through a circular aperture (field stop), so
        # fit it in either case: used to overlay on the preview and to get an
        # accurate FOV area for concentration. Seeded on the ROI center with a
        # 20 µm minimum diameter. If the fit fails, fall back to a circle
        # inscribed in the region (not the full square crop). Skipped for the
        # 'custom' region (not a full circular aperture).
        # On the Nikon the aperture fitted on all the files together (one
        # circle, one area) replaces the per-image fit.
        aperture = (stack_aperture if stack_aperture is not None
                    else aperture_or_inscribed(image_data_cps, region, pix))

        top_left, top_right = st.columns(2)
        fig_pie = None
        pct_monomers = None
        cat_bins = cat_labels = None   # pie category binning, reused to pick the summary field
        thresholds = None
        single_ucnp_brightness_value = st.session_state.get("single_ucnp_brightness")

        with top_right:
            if not combined_df.empty:
                brightness_vals = combined_df['brightness_integrated'].values
                default_min_val = float(np.min(brightness_vals))
                default_max_val = float(np.max(brightness_vals))

                mc1, mc2 = st.columns(2)
                user_min_val_str = mc1.text_input("Min Brightness (pps)", value=f"{default_min_val:.2e}")
                user_max_val_str = mc2.text_input("Max Brightness (pps)", value=f"{default_max_val:.2e}")

                try:
                    user_min_val = float(user_min_val_str)
                    user_max_val = float(user_max_val_str)
                except ValueError:
                    st.warning("Please enter valid numbers (you can use scientific notation like 1e6).")
                    st.stop()

                if user_min_val >= user_max_val:
                    st.warning("Min brightness must be less than max brightness.")
                else:
                    # Single-particle brightness defaults to the GMM μ of the
                    # *current* data within the current range (the same fit drawn
                    # on the histogram). Re-seed whenever that fit changes (new
                    # files, reprocessing, range edits) so a value from a previous
                    # dataset is never carried over; a manual edit sticks only
                    # until the fit changes.
                    in_range = brightness_vals[(brightness_vals >= user_min_val)
                                               & (brightness_vals <= user_max_val)]
                    _, mu_fit, _ = fit_brightness_gmm(in_range, pick="lowest")
                    if mu_fit is None:
                        mu_fit = float(np.median(in_range)) if in_range.size else user_min_val
                    mu_fit = float(np.clip(mu_fit, user_min_val, user_max_val))
                    if (st.session_state.get("_mono_spb_fit") != mu_fit
                            or "mono_spb" not in st.session_state):
                        st.session_state["_mono_spb_fit"] = mu_fit
                        st.session_state["mono_spb"] = mu_fit
                    # Keep any manual value inside the (possibly narrowed) bounds.
                    st.session_state["mono_spb"] = float(np.clip(
                        st.session_state["mono_spb"], user_min_val, user_max_val))

                    bc1, bc2 = st.columns(2)
                    num_bins = bc1.number_input("# Bins:", min_value=1, step=1, key="mono_num_bins")
                    single_ucnp_brightness_value = bc2.number_input(
                        "Single Particle Brightness (pps)",
                        min_value=user_min_val,
                        max_value=user_max_val,
                        format="%.4g",
                        key="mono_spb",
                        help=f"Defaults to the GMM fit μ of the current data in range "
                             f"({mu_fit:.3g} pps); re-fits whenever the data or range change.",
                    )
                    st.session_state["single_ucnp_brightness"] = float(single_ucnp_brightness_value)

                    thresholds = thresholds_from_single_brightness(single_ucnp_brightness_value)

                    fig_hist_final, _, _ = plot_histogram(
                        combined_df,
                        min_val=user_min_val,
                        max_val=user_max_val,
                        num_bins=num_bins,
                        thresholds=thresholds,
                        pick="lowest",
                    )
                    fig_hist_final.set_size_inches(5, 3)
                    fig_hist_final.tight_layout()
                    st.pyplot(fig_hist_final)
                    plt.close(fig_hist_final)

                    bins_for_pie = [user_min_val] + [t for t in thresholds if user_min_val < t < user_max_val] + [user_max_val]
                    bins_for_pie = sorted(bins_for_pie)
                    num_bins_pie = len(bins_for_pie) - 1
                    labels_for_pie = CATEGORY_ORDER[:num_bins_pie]

                    if len(labels_for_pie) != num_bins_pie:
                        st.warning(f"Label/bin mismatch: {len(labels_for_pie)} labels for {num_bins_pie} bins.")
                    else:
                        cat_bins, cat_labels = bins_for_pie, labels_for_pie
                        categories = pd.cut(
                            combined_df['brightness_integrated'],
                            bins=bins_for_pie,
                            right=False,
                            include_lowest=True,
                            labels=labels_for_pie,
                        )
                        category_counts = categories.value_counts().reset_index()
                        category_counts.columns = ['Category', 'Count']
                        n_in_range = int(categories.notna().sum())
                        if n_in_range:
                            pct_monomers = round(
                                100.0 * int((categories == "Monomers").sum()) / n_in_range, 1)

                        fig_pie = px.pie(
                            category_counts,
                            values='Count',
                            names='Category',
                            color='Category',
                            color_discrete_map=CATEGORY_COLORS,
                        )
                        fig_pie.update_traces(textposition='inside', textinfo='percent+label', textfont_size=11)
                        fig_pie.update_layout(
                            font=dict(size=11),
                            showlegend=False,
                            height=260,
                            margin=dict(l=0, r=0, t=0, b=0),
                        )

        single_ucnp_brightness_value = st.session_state.get(
            "single_ucnp_brightness", single_ucnp_brightness_value
        )


        with top_left:
            if not selected_file_name:
                st.info("Upload .sif files to view results.")
            elif data_to_plot is None:
                st.error(f"Data for file '{selected_file_name}' not found.")
            else:
                fig_image = plot_monomer_brightness(
                    image_data_cps,
                    df_selected,
                    show_fits=show_fits,
                    normalization=normalization,
                    pix_size_um=pix,
                    cmap=st.session_state.get("monomers_cmap", "plasma"),
                    single_ucnp_brightness=single_ucnp_brightness_value,
                    interactive=True,
                    vmax=display_vmax,
                )
                if aperture is not None:
                    a = aperture
                    fig_image.add_shape(
                        type='circle', xref='x', yref='y',
                        x0=a['cx'] - a['r'], x1=a['cx'] + a['r'],
                        y0=a['cy'] - a['r'], y1=a['cy'] + a['r'],
                        line=dict(color='cyan', width=2, dash='dot'),
                    )
                fig_image.update_layout(height=430, margin=dict(l=0, r=0, t=20, b=0))
                fmt = save_format.lower()
                if fmt not in {"png", "jpeg", "jpg", "svg", "webp"}:
                    fmt = "png"
                st.plotly_chart(
                    fig_image,
                    use_container_width=True,
                    config={
                        "displaylogo": False,
                        "modeBarButtonsToRemove": ["select2d", "lasso2d", "toggleSpikelines"],
                        "toImageButtonOptions": {"format": fmt},
                    },
                )
                html_bytes = fig_image.to_html().encode("utf-8")
                st.download_button(
                    label="Download PSFs (HTML)",
                    data=html_bytes,
                    file_name=f"{selected_file_name}.html",
                    mime="text/html",
                )

        processed = kept_data
        if processed:
            psf_counts = {os.path.basename(name): len(processed[name]["df"]) for name in processed.keys()}

            def extract_sif_number(filename):
                m = re.search(r'_([0-9]+)\.sif$', filename)
                return m.group(1) if m else filename

            file_names = [extract_sif_number(n) for n in psf_counts.keys()]
            counts = list(psf_counts.values())
            mean_count = np.mean(counts) if counts else 0

            # Illuminated FOV area (µm²) per file, averaged: the counting area
            # that turns particle counts into a concentration. Fit per image so
            # MCL (60×) and Nikon (100×) automatically get their true, different
            # fields of view (differing in both pixel size and pixel count).
            if stack_aperture is not None:
                _areas = [stack_aperture["area_px"] * pix ** 2] * len(processed)
            else:
                _areas = [
                    a for a in (
                        aperture_area_um2(processed[nm].get("image"), region, pix)
                        for nm in processed.keys()
                    )
                    if a and np.isfinite(a) and a > 0
                ]
            mean_area_um2 = float(np.mean(_areas)) if _areas else None

            # ---------------- Row 2: pie · PSF counts · concentration ------
            r2_pie, r2_counts, r2_conc = st.columns(3)

            with r2_pie:
                st.caption("Population breakdown")
                if fig_pie is not None:
                    st.plotly_chart(fig_pie, use_container_width=True)

            with r2_counts:
                st.caption("PSF counts per file")
                fig_count, ax_count = plt.subplots(figsize=(4.5, 3))
                ax_count.bar(file_names, counts)
                ax_count.axhline(
                    mean_count,
                    color=CATEGORY_COLORS["Multimers"],
                    linestyle='--',
                    label=f'Avg = {mean_count:.1f}',
                    linewidth=0.8,
                )
                ax_count.set_ylabel("# Fit PSFs", fontsize=10)
                ax_count.set_xlabel("SIF #", fontsize=10)
                ax_count.legend(fontsize=9)
                ax_count.tick_params(axis='x', labelsize=8)
                ax_count.tick_params(axis='y', labelsize=8)
                HWT_aesthetic()
                fig_count.tight_layout()
                st.pyplot(fig_count)
                plt.close(fig_count)

            with r2_conc:
                st.caption("Concentration estimate")
                if not st.session_state.get("estimate_conc"):
                    st.caption("Enable *Estimate concentration* in the sidebar.")
                else:
                    dilution = st.session_state.get("dilution")

                    if dilution is None:
                        st.warning("Enter a valid dilution.")
                    elif not counts:
                        st.info("No particles detected.")
                    else:
                        est = estimate_concentration(
                            ppv=mean_count, dilution=dilution, area_um2=mean_area_um2
                        )

                        # --- Error analysis -------------------------------
                        # Concentration is linear in ppv (the geometric factors
                        # A_fov and h are treated as exact), so the fractional
                        # error carries straight through: σ_M/M = σ_ppv/ppv.
                        # We use the
                        # field-to-field SD of the PSF counts and report the
                        # standard error of the mean (SD/√N) as the uncertainty
                        # on the mean-derived concentration.
                        n_fields = len(counts)
                        counts_sd = float(np.std(counts, ddof=1)) if n_fields > 1 else 0.0
                        counts_sem = counts_sd / np.sqrt(n_fields) if n_fields > 1 else 0.0
                        rel_err = counts_sem / mean_count if mean_count else 0.0
                        cv = counts_sd / mean_count if mean_count else 0.0
                        molarity_err = est["molarity"] * rel_err
                        diluted_err = est["conc_diluted_M"] * rel_err

                        st.metric("Stock concentration", _format_molarity(est["molarity"]))
                        if n_fields > 1:
                            st.caption(
                                f"± {_format_molarity(molarity_err)}  "
                                f"(SEM, n={n_fields} fields, CV={cv:.0%})"
                            )
                        else:
                            st.caption("Single field, no error estimate (need at least 2 files).")
                        reported_ppv = est["ppv"] * dilution
                        st.metric("Avg particles / view (× dilution)",
                                  f"{reported_ppv:.3g} ppv")

                        with st.expander("Show calculation", expanded=False):
                            area_now = est.get("area_um2")
                            h_um = est.get("column_height_um")
                            v_fov_L = (area_now * h_um * 1e-15
                                       if area_now and h_um
                                       and np.isfinite(area_now) and np.isfinite(h_um)
                                       else float("nan"))
                            calc = "\n".join([
                                f"measured ppv (avg/view)  = {est['ppv']:.4g}",
                                f"reported ppv = measured·dilution = {reported_ppv:.4g}",
                                "",
                                "-- settled (2D collection) model --",
                                f"well diameter            = {WELL_DIAMETER_UM:.0f} µm",
                                f"loaded volume            = {LOADED_VOLUME_UL:g} µL",
                                f"column height h = V/A_well = {h_um:.4g} µm",
                                (f"FOV footprint A_fov      = {area_now:.4g} µm²  (aperture, avg of {len(_areas)})"
                                 if area_now and np.isfinite(area_now)
                                 else "FOV footprint A_fov      = (unavailable)"),
                                f"volume above 1 FOV = A_fov·h = {v_fov_L:.4g} L",
                                f"diluted molarity = ppv/(N_A·A_fov·h) = {_format_molarity(est['conc_diluted_M'])}"
                                + (f" ± {_format_molarity(diluted_err)}" if n_fields > 1 else ""),
                                f"× dilution {dilution:g}",
                                f"stock molarity           = {_format_molarity(est['molarity'])}"
                                + (f" ± {_format_molarity(molarity_err)}" if n_fields > 1 else ""),
                                "",
                                "-- error analysis (from PSF-count spread) --",
                                f"n fields                 = {n_fields}",
                                f"PSF count SD             = {counts_sd:.3g}",
                                f"SEM = SD/√n              = {counts_sem:.3g}",
                                f"relative error SEM/mean  = {rel_err:.1%}",
                                f"CV = SD/mean             = {cv:.1%}",
                                "σ_M/M = σ_ppv/ppv  (M is linear in ppv)",
                                "",
                                "C_stock = ppv/(N_A·A_fov·h) · dilution",
                            ])
                            st.code(calc, language="text")

            # ---------------- Summary image (downloadable TIFF) -----------
            if st.session_state.get("mono_gen_summary", True) and counts:
                st.divider()
                st.subheader("Summary image")

                # Field closest to the dataset on both PSF count and population mix.
                best_name, best_info = pick_representative_field(
                    processed, mean_count, cat_bins, cat_labels)
                best = processed[best_name]
                summ_img = best.get("image")
                summ_df = best.get("df")

                ppv_sd = float(np.std(counts, ddof=1)) if len(counts) > 1 else 0.0
                summ_ap = (stack_aperture if stack_aperture is not None
                           else aperture_or_inscribed(summ_img, region, pix))

                spb = st.session_state.get("single_ucnp_brightness")
                dilution = st.session_state.get("dilution")
                microscope = st.session_state.get("microscope", "MCL")

                # Computed % monomers, the same in-range breakdown as the pie,
                # used to seed the editable estimate below.
                pct_auto = pct_monomers
                # Re-seed the estimate only when the computed value changes, so a
                # manual edit isn't clobbered on every rerun.
                if st.session_state.get("_mono_pct_auto") != pct_auto:
                    st.session_state["_mono_pct_auto"] = pct_auto
                    st.session_state["mono_summ_pct_val"] = (
                        pct_auto if pct_auto is not None else 0.0
                    )

                prev_col, opt_col = st.columns([1, 1])

                # Per-field toggles for the annotation block and overlays.
                with opt_col:
                    st.caption("Include on summary image")
                    st.checkbox("Concentration", key="mono_summ_conc")
                    st.checkbox("PPV ± SD (at imaged dilution)", key="mono_summ_ppv")
                    st.checkbox("Dilution", key="mono_summ_dil")
                    st.checkbox("Microscope", key="mono_summ_scope")
                    mc_a, mc_b = st.columns([1, 1])
                    mc_a.checkbox("Est. % monomers", key="mono_summ_monomer")
                    mc_b.number_input(
                        "Est. % monomers", min_value=0.0, max_value=100.0, step=1.0,
                        format="%.1f", key="mono_summ_pct_val",
                        label_visibility="collapsed",
                        help="Prefilled from the brightness histogram (fraction "
                             "below 2× single-particle brightness); edit to override.",
                        disabled=not st.session_state.get("mono_summ_monomer"),
                    )
                    st.checkbox("PSF fits", key="mono_summ_psf")
                    st.checkbox("Brightness fits", key="mono_summ_bright")

                # Build annotation lines, estimated concentration first.
                ann = []
                if st.session_state.get("mono_summ_conc"):
                    if dilution is not None and mean_count:
                        est_s = estimate_concentration(
                            ppv=mean_count, dilution=dilution, area_um2=mean_area_um2
                        )
                        rel = (ppv_sd / np.sqrt(len(counts)) / mean_count
                               if len(counts) > 1 else 0.0)
                        ann.append(_format_molarity_pm(est_s['molarity'],
                                                       est_s['molarity'] * rel if rel else None))
                    else:
                        ann.append("set dilution for conc.")
                if st.session_state.get("mono_summ_ppv"):
                    # Measured ppv of the imaged (diluted) sample, not scaled to stock.
                    ann.append(f"{mean_count:.3g} ± {ppv_sd:.2g} ppv")
                if st.session_state.get("mono_summ_dil") and dilution is not None:
                    ann.append(f"{_sci_compact(dilution)} dilution")
                if st.session_state.get("mono_summ_scope"):
                    ann.append(f"{microscope}")
                if st.session_state.get("mono_summ_monomer"):
                    ann.append(f"~{float(st.session_state['mono_summ_pct_val']):.0f}% mono")

                if summ_img is None:
                    st.info("No image available for the summary.")
                else:
                    fig_summ = build_summary_image(
                        summ_img, summ_df,
                        pix_size_um=pix,
                        cmap=st.session_state.get("monomers_cmap", "gray"),
                        normalization=st.session_state.get("mono_normalization", False),
                        single_ucnp_brightness=float(spb) if spb else None,
                        aperture=summ_ap,
                        annotation_lines=ann,
                        title=os.path.basename(best_name),
                        show_psf_fits=st.session_state.get("mono_summ_psf", False),
                        show_brightness_fits=st.session_state.get("mono_summ_bright", False),
                        vmax=display_vmax,
                    )
                    # Show in a half-width column so the high-DPI render is
                    # downscaled (crisp) rather than stretched up (pixelated).
                    prev_col.pyplot(fig_summ, use_container_width=True)

                    base = extract_sif_number(os.path.basename(best_name))
                    buf = io.BytesIO()
                    try:
                        fig_summ.savefig(buf, format="tiff", dpi=800, bbox_inches="tight")
                        mime, ext = "image/tiff", "tif"
                    except Exception:
                        buf = io.BytesIO()
                        fig_summ.savefig(buf, format="png", dpi=800, bbox_inches="tight")
                        mime, ext = "image/png", "png"
                        st.caption("TIFF unavailable (Pillow missing?), exported PNG instead.")
                    plt.close(fig_summ)
                    buf.seek(0)
                    st.download_button(
                        "Download summary image",
                        data=buf.getvalue(),
                        file_name=f"summary_sif{base}.{ext}",
                        mime=mime,
                    )
                    cap = (f"Most representative field: {os.path.basename(best_name)}: "
                           f"{len(summ_df)} PSFs vs avg {mean_count:.1f}")
                    frac, pooled = best_info.get("frac"), best_info.get("pooled")
                    if frac is not None and pooled is not None:
                        cap += "; " + ", ".join(
                            f"{c.lower()} {100 * frac[i]:.0f}% (all {100 * pooled[i]:.0f}%)"
                            for i, c in enumerate(CATEGORY_ORDER) if frac[i] or pooled[i])
                    st.caption(cap + ". Chosen on both PSF count and population mix.")
