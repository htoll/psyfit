"""Find the circular field-stop aperture on a set of frames, and crop to it.

Nikon ("Mr Beam") frames hold one imaging aperture near a corner of the sensor
and, diagonally opposite, a spectrally dispersed copy of it. The analysis tools
used to cut the imaging aperture out with a fixed box (``image[-280:, :280]``).
The stop is 250-290 px across and the alignment moves by tens of pixels between
sessions, so that box regularly sliced particles off one side of the aperture
while letting the dispersed channel into the opposite corner.

This module finds the aperture on the data instead:

1. **Background of the stack.** The per-pixel median over all the files drops
   the particles (each field has them somewhere else) and keeps the illumination
   common to every frame; a grey opening then removes what is left of them
   without moving the edge of anything as large as the aperture.
2. **Circle search.** For a candidate circle the background is sampled on three
   rings, just inside it, just outside it and a little further out. Around the
   true edge the inside is lit and both outside rings are dark. The far ring is
   what tells the edge of the stop from the illumination falling off *inside*
   it, where the slope simply carries on outwards. The score is the median over
   the ring, so the dispersed channel touching one side, a stop that is partly
   off the sensor, or a few leftover particles do not move it.
3. **Acceptance.** A fit is kept only if the step is there most of the way round
   the ring and stands well clear of its own scatter. Otherwise callers fall
   back to the fixed box and say so.

Checked against the lab's sample data (44 Nikon stacks, 357 frames): every
stack is fitted, and stacks from one session agree to 1-2 px. Fitted one frame
at a time, the hardest case, 312 frames pass, all within 5 px of their stack's
answer, and the other 45 are declined.

Coordinates are raw-array pixels throughout: ``x`` is the column and ``y`` the
row of the frame as ``integrate_sif`` reads it (not flipped).
"""

import numpy as np
from scipy import ndimage

# Side of the historical fixed crop, ``image[-FIXED_CROP_PX:, :FIXED_CROP_PX]``
# (the "Mr Beam" branch of ``utils.integrate_sif``).
FIXED_CROP_PX = 280

# Choices offered by the tools that analyse Nikon frames.
FIT_APERTURE = "Fit aperture"
FIXED_CORNER = "Fixed corner"
REGION_MODES = [FIT_APERTURE, FIXED_CORNER]
REGION_HELP = (
    "Where on the frame to look for particles.\n"
    "- Fit aperture: find the circular aperture on the sum of all uploaded "
    "files and analyse everything inside it. Follows the alignment from "
    "session to session.\n"
    "- Fixed corner: the old fixed 280 px box in the corner of the frame. "
    "Cuts particles off whenever the aperture has moved.\n\n"
    "The detection threshold is set from the same box either way, so the two "
    "differ only in which particles are inside the region."
)

# The analysed region is the fitted circle grown by this much. The stop is an
# iris (a polygon), so its corners reach a few pixels past the best-fit circle.
REGION_MARGIN_PX = 6

# --- Search settings (pixels of an unbinned 512 x 512 frame) ---
_R_RANGE = (100.0, 165.0)   # radii tried; the stop has measured 124-147
_SPAN = 60.0                # how far from the fixed crop's centre to look
_STEPS = (4.0, 2.0, 1.0)    # coarse-to-fine grid; each must divide the one before
_RING_PX = 4.0              # rings at r - 4 (in), r + 4 (out) and r + 12 (far)
_N_ANGLES = 144
_MIN_ON_SENSOR = 0.6        # share of the ring that must be on the sensor
_MIN_POSITIVE = 0.8         # share of the ring where the step must be there
# Median step in standard errors of that median. On the sample data every stack
# scores 11.4 or more and no wrong single-frame fit scores above 10.7.
_MIN_CONFIDENCE = 11.0
_MAX_MEDIAN_FRAMES = 48     # frames used for the per-pixel median


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------
def fixed_roi(shape):
    """The historical fixed crop as ``(row0, row1, col0, col1)`` slice bounds."""
    H, W = shape[:2]
    return (max(H - FIXED_CROP_PX, 0), H, 0, min(FIXED_CROP_PX, W))


def region_roi(ap, shape, margin=REGION_MARGIN_PX):
    """Bounding box of the analysed circle, clipped to the frame, as slice bounds."""
    H, W = shape[:2]
    R = ap["r"] + margin
    row0 = int(np.clip(np.floor(ap["cy"] - R), 0, H))
    row1 = int(np.clip(np.ceil(ap["cy"] + R) + 1, 0, H))
    col0 = int(np.clip(np.floor(ap["cx"] - R), 0, W))
    col1 = int(np.clip(np.ceil(ap["cx"] + R) + 1, 0, W))
    return (row0, row1, col0, col1)


def in_crop(ap, roi, margin=0.0):
    """The aperture in the pixel coordinates of an image cropped to ``roi``.

    Same keys the Monomer tool's per-image fit returns, so it can stand in for
    it (overlay and counting area). ``margin`` grows the radius.
    """
    return {"cx": ap["cx"] - roi[2], "cy": ap["cy"] - roi[0],
            "r": ap["r"] + margin, "area_px": ap["area_px"], "fit": "stack"}


def _disk_mask(shape, cx, cy, r):
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    return (xx - cx) ** 2 + (yy - cy) ** 2 <= r ** 2


def cut_by(ap, roi, shape):
    """How much of the aperture a rectangular crop misses.

    Returns ``(fraction, sides)``: the share of the aperture's on-sensor area
    lying outside ``roi``, and how many pixels it sticks out past each side of
    the box, e.g. ``{"right": 11, "bottom": 4}``. Sides are named as the frame
    is displayed (row 0 at the bottom).
    """
    disk = _disk_mask(shape, ap["cx"], ap["cy"], ap["r"])
    inside = np.zeros(shape[:2], dtype=bool)
    inside[roi[0]:roi[1], roi[2]:roi[3]] = True
    total = int(disk.sum())
    fraction = float((disk & ~inside).sum()) / total if total else 0.0
    H, W = shape[:2]
    over = {
        "left": roi[2] - max(ap["cx"] - ap["r"], 0),
        "right": min(ap["cx"] + ap["r"], W - 1) - (roi[3] - 1),
        "bottom": roi[0] - max(ap["cy"] - ap["r"], 0),
        "top": min(ap["cy"] + ap["r"], H - 1) - (roi[1] - 1),
    }
    return fraction, {k: int(round(v)) for k, v in over.items() if v >= 1}


def off_sensor(ap, shape):
    """Pixels by which the aperture runs past each edge of the sensor."""
    H, W = shape[:2]
    over = {
        "left": -(ap["cx"] - ap["r"]),
        "right": (ap["cx"] + ap["r"]) - (W - 1),
        "bottom": -(ap["cy"] - ap["r"]),
        "top": (ap["cy"] + ap["r"]) - (H - 1),
    }
    return {k: int(round(v)) for k, v in over.items() if v >= 1}


# ---------------------------------------------------------------------------
# Finding the aperture
# ---------------------------------------------------------------------------
def _disk_footprint(radius):
    y, x = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    return x * x + y * y <= radius * radius


def stack_background(frames):
    """Illumination common to a stack of frames, with the particles taken out.

    ``frames`` is ``(n, H, W)``. With three or more frames the per-pixel median
    does most of the work; one or two frames lean on the opening alone.
    """
    frames = np.asarray(frames, dtype=np.float32)
    n = frames.shape[0]
    if n >= 3:
        if n > _MAX_MEDIAN_FRAMES:
            pick = np.unique(np.linspace(0, n - 1, _MAX_MEDIAN_FRAMES).round().astype(int))
            frames = frames[pick]
        bg = np.median(frames, axis=0)
    elif n == 2:
        bg = frames.min(axis=0)
    else:
        bg = frames[0]
    bg = ndimage.median_filter(bg.astype(float), size=5)
    bg = ndimage.grey_opening(bg, footprint=_disk_footprint(6), mode="nearest")
    return ndimage.gaussian_filter(bg, sigma=2)


def _ring_scores(bg, cxs, cys, rs):
    """Edge score of every circle on the grid ``cys x cxs x rs``.

    Returns ``(score, on_sensor, mad)``, each shaped ``(len(cys), len(cxs),
    len(rs))``; ``score`` is NaN where the circle is not admissible.
    """
    H, W = bg.shape
    t = np.linspace(0.0, 2.0 * np.pi, _N_ANGLES, endpoint=False)
    cos, sin = np.cos(t), np.sin(t)
    CY, CX, R = (a[..., None] for a in np.meshgrid(cys, cxs, rs, indexing="ij"))

    def ring(radius):
        x = np.rint(CX + radius * cos).astype(np.intp)
        y = np.rint(CY + radius * sin).astype(np.intp)
        ok = (x >= 0) & (x < W) & (y >= 0) & (y < H)
        return bg[np.clip(y, 0, H - 1), np.clip(x, 0, W - 1)], ok

    v_in, _ = ring(R - _RING_PX)
    v_out, ok_out = ring(R + _RING_PX)
    v_far, ok_far = ring(R + 3 * _RING_PX)
    ok = ok_out & ok_far
    # Lit inside, dark outside, and still dark further out: a slope that keeps
    # going past the ring (illumination falloff inside the stop) cancels.
    step = np.where(ok, (v_in - v_out) - np.maximum(v_out - v_far, 0.0), np.nan)

    n_ok = ok.sum(axis=-1)
    on_sensor = n_ok / float(_N_ANGLES)
    with np.errstate(all="ignore"):
        score = np.nanmedian(step, axis=-1)
        mad = np.nanmedian(np.abs(step - score[..., None]), axis=-1)
        positive = np.nansum(step > 0, axis=-1) / np.maximum(n_ok, 1)
    score[(on_sensor < _MIN_ON_SENSOR) | (positive < _MIN_POSITIVE)] = np.nan
    return score, on_sensor, mad


def _search(bg, seed):
    """Best-scoring circle on ``bg`` around ``seed``, before any acceptance test.

    Returns ``(cx, cy, r, score, on_sensor, mad)`` or None.
    """
    lo = (seed[0] - _SPAN, seed[1] - _SPAN, _R_RANGE[0])
    hi = (seed[0] + _SPAN, seed[1] + _SPAN, _R_RANGE[1])
    grids = [np.arange(a, b + 1e-9, _STEPS[0]) for a, b in zip(lo, hi)]
    best = None
    for level, step in enumerate(_STEPS):
        if level:
            reach = _STEPS[level - 1]
            grids = [np.arange(max(c - reach, a), min(c + reach, b) + 1e-9, step)
                     for c, a, b in zip(best[:3], lo, hi)]
        cxs, cys, rs = grids
        score, on_sensor, mad = _ring_scores(bg, cxs, cys, rs)
        if not np.isfinite(score).any():
            return None
        k = np.unravel_index(np.nanargmax(score), score.shape)
        best = (float(cxs[k[1]]), float(cys[k[0]]), float(rs[k[2]]),
                float(score[k]), float(on_sensor[k]), float(mad[k]))
    return best


def find_aperture(frames, seed=None):
    """Locate the circular aperture on ``frames`` (``(n, H, W)`` or one 2D frame).

    Returns ``{cx, cy, r, area_px, confidence, on_sensor, n_frames}`` in raw
    pixels, or None when no edge passes the acceptance tests. ``area_px`` is
    the part of the circle that is on the sensor. ``seed`` is the ``(x, y)`` to
    search around; by default the centre of the fixed crop.
    """
    frames = np.asarray(frames)
    if frames.ndim == 2:
        frames = frames[None]
    if frames.ndim != 3 or frames.shape[0] == 0 or min(frames.shape[1:]) < 2 * _R_RANGE[0]:
        return None
    H, W = frames.shape[1:]
    if seed is None:
        r0, r1, c0, c1 = fixed_roi((H, W))
        seed = ((c0 + c1) / 2.0, (r0 + r1) / 2.0)

    bg = stack_background(frames)
    if not np.isfinite(bg).all() or float(np.ptp(bg)) == 0.0:
        return None
    best = _search(bg, seed)
    if best is None:
        return None
    cx, cy, r, score, on_sensor, mad = best

    # A best fit sitting on the limit of the search is not a maximum.
    if (abs(cx - seed[0]) >= _SPAN - 0.5 or abs(cy - seed[1]) >= _SPAN - 0.5
            or r <= _R_RANGE[0] + 0.5 or r >= _R_RANGE[1] - 0.5):
        return None
    n_ring = _N_ANGLES * on_sensor
    confidence = score / (1.4826 * mad / np.sqrt(n_ring) + 1e-12)
    if not score > 0 or confidence < _MIN_CONFIDENCE:
        return None

    return {"cx": cx, "cy": cy, "r": r,
            "area_px": float(_disk_mask((H, W), cx, cy, r).sum()),
            "confidence": float(confidence), "on_sensor": on_sensor,
            "n_frames": int(frames.shape[0])}


def locate(frames):
    """Everything the tools need about where the aperture is on ``frames``.

    ``frames`` is a list of 2D arrays (raw orientation); the ones that do not
    share the first frame's shape are left out. Returns ``{ap, sum, n, shape}``:
    the fit (or None), the mean frame for the check plot, how many frames went
    in, and the frame shape. None when there is nothing to read.
    """
    frames = [np.asarray(f) for f in frames if f is not None]
    frames = [f for f in frames if f.ndim == 2 and f.size]
    if not frames:
        return None
    shape = frames[0].shape
    stack = np.stack([f for f in frames if f.shape == shape]).astype(np.float32)
    return {"ap": find_aperture(stack), "sum": stack.mean(axis=0),
            "n": int(stack.shape[0]), "shape": tuple(shape)}


def region_for(info, mode):
    """The region to analyse, from :func:`locate`'s result and the chosen mode.

    None means the fixed corner (asked for, or no aperture was found).
    Otherwise a dict:

    ``roi``            slice bounds of the crop, to pass as the analysis ROI
    ``circle``         ``(cx, cy, r)`` to keep detections inside, in the crop's
                       pixel coordinates
    ``aperture``       the fitted aperture in the crop's coordinates
    ``threshold_roi``  the box ``integrate_sif`` should take its detection
                       threshold from: the fixed corner. That threshold is the
                       mean and spread of a crop, so it moves with how much
                       dark surround the crop holds; pinning it to the old box
                       keeps the detection exactly as sensitive as it was, and
                       the fitted region then changes only which particles are
                       inside.
    """
    if info is None or info["ap"] is None or mode != FIT_APERTURE:
        return None
    roi = region_roi(info["ap"], info["shape"])
    grown = in_crop(info["ap"], roi, margin=REGION_MARGIN_PX)
    return {"roi": roi,
            "circle": (grown["cx"], grown["cy"], grown["r"]),
            "aperture": in_crop(info["ap"], roi),
            "threshold_roi": fixed_roi(info["shape"])}


# ---------------------------------------------------------------------------
# Applying it to detections
# ---------------------------------------------------------------------------
def keep_inside(processed, circle):
    """Drop detections outside ``circle`` from every file's dataframe.

    ``processed`` is the ``{name: {"df", "image", ...}}`` dict the tools pass
    around and ``circle`` is ``(cx, cy, r)`` in the same cropped-image pixels as
    the dataframes' ``x_pix`` / ``y_pix``. Returns ``(processed, combined_df)``
    like ``process_files``; the dropped positions are kept under each file's
    ``"outside"`` (an ``(n, 2)`` array of x, y) for the region check.
    """
    import pandas as pd

    cx, cy, r = circle
    kept, dfs = {}, []
    for name, item in processed.items():
        item = dict(item)
        df = item.get("df")
        outside = np.empty((0, 2))
        if df is not None and len(df) and {"x_pix", "y_pix"} <= set(df.columns):
            xy = df[["x_pix", "y_pix"]].to_numpy(dtype=float)
            inside = np.hypot(xy[:, 0] - cx, xy[:, 1] - cy) <= r
            outside = xy[~inside]
            item["df"] = df[inside].reset_index(drop=True)
        item["outside"] = outside
        kept[name] = item
        if item.get("df") is not None:
            dfs.append(item["df"])
    combined = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()
    return kept, combined


def stamp(df, ap):
    """Record the fitted aperture (full-frame pixels) on an exported dataframe."""
    if df is None or ap is None:
        return df
    df["aperture_cx"] = ap["cx"]
    df["aperture_cy"] = ap["cy"]
    df["aperture_r"] = ap["r"]
    return df


# ---------------------------------------------------------------------------
# The region check shown to the user
# ---------------------------------------------------------------------------
_EDGE_COLOR = "#00E5FF"     # fitted aperture / analysed region
_FIXED_COLOR = "#FFB000"    # the fixed corner box
_OUTSIDE_COLOR = "#FF3B30"  # detections left out

# Left-out detections beyond this share of all detections (and this many) mean
# the circle is probably not on the aperture.
_SUSPECT_OUTSIDE = (0.05, 5)


def _sides(over):
    return ", ".join(f"{px} px on the {side}" for side, px in over.items())


def check_figure(info, fit=None, outside_xy=None, height=520):
    """Plotly figure of the summed frames with the aperture and regions drawn.

    ``fit`` is :func:`region_for`'s result (None when the fixed corner is being
    analysed) and ``outside_xy`` the full-frame positions of detections that
    were left out.
    """
    import plotly.express as px
    import plotly.graph_objects as go

    img = np.asarray(info["sum"], dtype=float)
    floor = float(np.percentile(img, 0.5))
    disp = np.log10(np.clip(img - floor, 0.0, None) + 1.0)
    fig = px.imshow(disp, origin="lower", aspect="equal",
                    color_continuous_scale="gray",
                    zmin=float(np.percentile(disp, 2)),
                    zmax=float(np.percentile(disp, 99.9)))
    fig.data[0].hovertemplate = "x=%{x:.0f} px<br>y=%{y:.0f} px<extra></extra>"
    fig.update_layout(height=height, margin=dict(l=0, r=0, t=0, b=0),
                      coloraxis_showscale=False,
                      legend=dict(orientation="h", yanchor="bottom", y=1.0,
                                  xanchor="left", x=0.0))

    def legend_line(name, color, dash):
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", name=name,
                                 line=dict(color=color, width=2, dash=dash)))

    def box(bounds, dash):
        r0, r1, c0, c1 = bounds
        fig.add_shape(type="rect", x0=c0 - 0.5, x1=c1 - 0.5, y0=r0 - 0.5,
                      y1=r1 - 0.5, line=dict(color=_FIXED_COLOR, width=2, dash=dash))

    def circle(cx, cy, r, dash):
        fig.add_shape(type="circle", x0=cx - r, x1=cx + r, y0=cy - r, y1=cy + r,
                      line=dict(color=_EDGE_COLOR, width=2, dash=dash))

    ap = info["ap"]
    if ap is not None:
        circle(ap["cx"], ap["cy"], ap["r"], "dot")
        legend_line("Fitted aperture", _EDGE_COLOR, "dot")
    if fit is not None:
        circle(ap["cx"], ap["cy"], ap["r"] + REGION_MARGIN_PX, "solid")
        legend_line("Analysed region", _EDGE_COLOR, "solid")
        box(fixed_roi(info["shape"]), "dash")
        legend_line("Fixed corner (not used)", _FIXED_COLOR, "dash")
    else:
        box(fixed_roi(info["shape"]), "solid")
        legend_line("Analysed region (fixed corner)", _FIXED_COLOR, "solid")

    if outside_xy is not None and len(outside_xy):
        fig.add_trace(go.Scatter(
            x=outside_xy[:, 0], y=outside_xy[:, 1], mode="markers",
            name="Left out (outside the aperture)",
            marker=dict(symbol="x", size=8, color=_OUTSIDE_COLOR),
            hovertemplate="left out<br>x=%{x:.0f} px<br>y=%{y:.0f} px<extra></extra>",
        ))

    H, W = info["shape"]
    fig.update_xaxes(range=[-0.5, W - 0.5], constrain="domain", showgrid=False,
                     zeroline=False)
    fig.update_yaxes(range=[-0.5, H - 0.5], scaleanchor="x", scaleratio=1,
                     showgrid=False, zeroline=False)
    return fig


def render_region_check(info, mode, *, fit=None, pix_size_um=None, processed=None,
                        key="region_check", fallback_hint=""):
    """Say where the aperture was found and let the user check it.

    A one-line status, a warning when the analysed region is not the fitted
    aperture, is known to cut it, or leaves a suspicious share of detections
    outside, and an expander holding the summed frames with the aperture, the
    analysed region and any left-out detections drawn on them.

    ``info`` is :func:`locate`'s result, ``mode`` one of ``REGION_MODES``,
    ``fit`` :func:`region_for`'s result and ``processed`` the results after
    :func:`keep_inside`. ``fallback_hint`` is appended to the warning shown
    when no aperture is found (what the user can do about it in this tool).
    """
    import streamlit as st

    if info is None:
        return
    ap, shape, n = info["ap"], info["shape"], info["n"]
    files = "1 file" if n == 1 else f"the sum of {n} files"

    outside_xy, n_kept = None, 0
    if fit is not None and processed:
        n_kept = sum(len(item["df"]) for item in processed.values()
                     if item.get("df") is not None)
        pts = [item["outside"] for item in processed.values()
               if len(item.get("outside", ()))]
        if pts:
            outside_xy = np.vstack(pts) + [fit["roi"][2], fit["roi"][0]]
    n_out = 0 if outside_xy is None else len(outside_xy)

    suspect = False
    if ap is None:
        if mode == FIT_APERTURE:
            st.warning(
                f"Could not find the aperture edge on {files} (too dim, or too "
                "few particles to outline it), so the fixed corner region is "
                f"used. Check it below. {fallback_hint}".rstrip())
        else:
            st.caption(f"**Region:** fixed corner. No aperture edge was found on "
                       f"{files} to check it against.")
    else:
        size = f"{2 * ap['r']:.0f} px across"
        if pix_size_um:
            size += f" ({2 * ap['r'] * pix_size_um:.1f} µm)"
        where = (f"aperture found on {files}, centred at x {ap['cx']:.0f}, "
                 f"y {ap['cy']:.0f} and {size}")
        lost, over = cut_by(ap, fixed_roi(shape), shape)
        clipped = lost >= 0.005 or any(px >= 3 for px in over.values())
        if fit is not None:
            note = f"**Region:** {where}."
            if clipped:
                note += (f" The fixed corner would have cut off {lost:.1%} of it "
                         f"({_sides(over)}).")
            sensor = off_sensor(ap, shape)
            if sensor:
                note += (f" It runs off the camera sensor ({_sides(sensor)}); "
                         "that part is not imaged.")
            share, count = _SUSPECT_OUTSIDE
            suspect = n_out >= count and n_out > share * (n_out + n_kept)
            if n_out and not suspect:
                note += (f" {n_out} detection{'s' if n_out != 1 else ''} outside "
                         "the aperture left out.")
            st.caption(note)
            if suspect:
                st.warning(
                    f"{n_out} of {n_out + n_kept} detections fall outside the "
                    "fitted aperture and were left out (red crosses below). "
                    "If they are real particles the fit is off: set **Region** "
                    f"to **{FIXED_CORNER}**. {fallback_hint}".rstrip())
        elif clipped:
            st.warning(
                f"The fixed corner region cuts off {lost:.1%} of the aperture "
                f"on these files ({_sides(over)}). Set **Region** to "
                f"**{FIT_APERTURE}** to include it.")
        else:
            st.caption(f"**Region:** fixed corner; {where}, which fits inside it.")

    expanded = suspect or (ap is None and mode == FIT_APERTURE)
    with st.expander("Region check", expanded=expanded):
        shown = (f"All {n} uploaded files averaged" if n > 1
                 else "The uploaded file")
        st.caption(
            f"{shown}, log scale, so every particle shows at once. Particles "
            "of the round aperture at the top left that lie outside the "
            "analysed region are being missed. The streaked copy at the "
            "bottom right is the dispersed channel and is not analysed.")
        st.plotly_chart(
            check_figure(info, fit, outside_xy=outside_xy),
            use_container_width=True, key=key,
            config={"displaylogo": False,
                    "modeBarButtonsToRemove": ["select2d", "lasso2d"]})
