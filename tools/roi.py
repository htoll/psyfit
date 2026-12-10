"""Shared helpers for a user-drawn rectangular Region Of Interest (ROI).

The analysis tools (Brightness WF/Conf, Get Spectra, Monomer Estimation) crop
the image to a named region before detecting particles. This module adds a
"Custom" option: the user drags a rectangle on a reference frame and analysis is
restricted to that box, with the box coordinates written into exported CSVs.

An ROI is a 4-tuple of raw-image pixel indices ``(row0, row1, col0, col1)`` --
i.e. numpy slice bounds into the *analysis* array (the same non-flipped array
that ``integrate_sif`` / ``integrate_dat`` operate on). Callers can slice
directly with ``image[row0:row1, col0:col1]``.

Drawing uses Plotly's box-select (via ``st.plotly_chart(on_select=...)``) rather
than an image-canvas component, so it stays compatible with current Streamlit.
Plotly reports selection coordinates as image array indices, so the returned
``(row0, row1, col0, col1)`` index ``image_2d`` directly -- no flip arithmetic.
The ``flip_display`` flag only chooses the visual y-orientation (``origin``) so
the drawing view matches how each tool normally shows its frames.

Two entry points:

* ``draw_roi`` -- just the drawing surface; the box lives only as long as the
  chart's selection does.
* ``roi_picker`` -- the full panel used by the Brightness tools: pick which
  uploaded image to draw on, draw the box or type its coordinates, and have it
  remembered for the rest of the session so the same ROI carries over to the
  next set of files.
"""

import os
import tempfile

import numpy as np
import streamlit as st
import plotly.express as px

try:
    import sif_parser
except Exception:  # pragma: no cover - only needed for the .sif reader
    sif_parser = None

# Named matplotlib colormaps -> Plotly continuous color scales.
_CMAP_TO_PLOTLY = {
    "gray": "gray", "grey": "gray", "hot": "hot", "viridis": "viridis",
    "plasma": "plasma", "magma": "magma", "inferno": "inferno", "hsv": "hsv",
}

# Column names stamped into exported dataframes.
ROI_COLUMNS = ("roi_row0", "roi_row1", "roi_col0", "roi_col1")

# Smallest usable ROI edge, in pixels.
_MIN_ROI_PX = 2
# Outline colour for the active ROI: reads on gray and on the warm colormaps.
_ROI_LINE = "#00E5FF"
_CHART_CONFIG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d"]}


def read_sif_raw_from_path(path):
    """Return the raw (non-flipped) counts-per-second array for a .sif path.

    This is the same orientation ``integrate_sif`` crops, so an ROI drawn on it
    slices that array directly. Returns ``None`` on failure.
    """
    if sif_parser is None:
        return None
    image_data, metadata = sif_parser.np_open(path, ignore_corrupt=True)
    image_data = image_data[0]  # (H, W)
    gain = metadata.get("GainDAC", 1) or 1
    exposure = metadata["ExposureTime"]
    accumulate = metadata["AccumulatedCycles"]
    return image_data * (5.0 / gain) / exposure / accumulate


def read_uploaded_sif_raw(uploaded_file):
    """Return the raw counts-per-second array for one uploaded .sif, or ``None``.

    Same orientation as :func:`read_sif_raw_from_path`. ``sif_parser`` reads
    from a path, so the upload is spilled to a temp file that is removed again
    straight away.
    """
    if uploaded_file is None or sif_parser is None:
        return None

    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".sif")
    try:
        with tmp:
            tmp.write(uploaded_file.getbuffer())
        return read_sif_raw_from_path(tmp.name)
    except Exception as e:  # noqa: BLE001 - surface it; the caller copes with None
        st.warning(f"Could not read {uploaded_file.name} for ROI drawing: {e}")
        return None
    finally:
        try:
            os.remove(tmp.name)
        except OSError:
            pass


def _selection_box(state):
    """Pull the drawn rectangle out of a Plotly selection state, or None.

    Returns ``(x0, x1, y0, y1)`` in image data (index) coordinates.
    """
    sel = None
    if isinstance(state, dict):
        sel = state.get("selection")
    elif state is not None:
        sel = getattr(state, "selection", None)
    if not sel:
        return None
    box = sel.get("box") if isinstance(sel, dict) else getattr(sel, "box", None)
    if not box:
        return None

    b = box[-1]  # most recent rectangle
    xs = b.get("x") if isinstance(b, dict) else None
    ys = b.get("y") if isinstance(b, dict) else None
    if not xs or not ys:
        return None
    return min(xs), max(xs), min(ys), max(ys)


def _valid_roi(row0, row1, col0, col1):
    """Return ``(row0, row1, col0, col1)`` as ints, or None if it is unusable.

    Unusable means negative, inverted, or under ``_MIN_ROI_PX`` on a side.
    """
    try:
        roi = tuple(int(v) for v in (row0, row1, col0, col1))
    except (TypeError, ValueError):
        return None
    row0, row1, col0, col1 = roi
    if min(roi) < 0 or row1 - row0 < _MIN_ROI_PX or col1 - col0 < _MIN_ROI_PX:
        return None
    return roi


def clip_roi(roi, shape):
    """Clip ``roi`` to an image of ``shape`` (H, W); None if too little is left."""
    if roi is None:
        return None
    H, W = shape[:2]
    row0, row1, col0, col1 = roi
    return _valid_roi(max(row0, 0), min(row1, H), max(col0, 0), min(col1, W))


def _box_to_roi(box, shape):
    """Convert a Plotly selection box ``(x0, x1, y0, y1)`` to slice bounds."""
    if box is None:
        return None
    H, W = shape[:2]
    x0, x1, y0, y1 = box  # data coords == array indices (col, row)

    col0 = int(np.clip(np.floor(x0), 0, W))
    col1 = int(np.clip(np.ceil(x1), 0, W))
    row0 = int(np.clip(np.floor(y0), 0, H))
    row1 = int(np.clip(np.ceil(y1), 0, H))
    return _valid_roi(row0, row1, col0, col1)


def _roi_figure(image_2d, *, cmap, log, flip_display, roi=None, ticks=False):
    """Plotly figure of ``image_2d`` set up for box-select, with ``roi`` outlined."""
    disp = image_2d
    if log:
        disp = np.log1p(np.clip(image_2d - np.nanmin(image_2d), 0, None))

    origin = "lower" if flip_display else "upper"
    scale = _CMAP_TO_PLOTLY.get(str(cmap).lower(), "gray")
    fig = px.imshow(disp, origin=origin, aspect="equal",
                    color_continuous_scale=scale)
    fig.update_layout(
        dragmode="select",
        margin=dict(l=0, r=0, t=0, b=0),
        coloraxis_showscale=False,
        height=520,
    )
    # Pixel tick labels help when the coordinates are being typed in.
    fig.update_xaxes(showticklabels=ticks, automargin=ticks)
    fig.update_yaxes(showticklabels=ticks, automargin=ticks)

    if roi is not None:
        row0, row1, col0, col1 = roi
        # Pixel i spans [i - 0.5, i + 0.5], so the slice [a:b] spans a-0.5 .. b-0.5.
        fig.add_shape(
            type="rect", layer="above",
            x0=col0 - 0.5, x1=col1 - 0.5, y0=row0 - 0.5, y1=row1 - 0.5,
            line=dict(color=_ROI_LINE, width=2),
        )
    return fig


def draw_roi(image_2d, key, *, cmap="gray", log=False, display_width=512,
             flip_display=True):
    """Render ``image_2d`` and let the user box-select a rectangular ROI on it.

    Uses Plotly's box-select tool. Returns ``(row0, row1, col0, col1)`` slice
    bounds into ``image_2d``, or ``None`` if no usable rectangle is selected.
    ``flip_display`` only sets the visual y-orientation (True -> ``origin='lower'``
    to match the tools' native display); the returned bounds index the array the
    same way regardless.
    """
    image_2d = np.asarray(image_2d, dtype=float)
    fig = _roi_figure(image_2d, cmap=cmap, log=log, flip_display=flip_display)

    st.caption("Use the **Box Select** tool (top-right of the plot) to drag a "
               "rectangle. Draw again to replace it.")
    state = st.plotly_chart(
        fig, key=key, on_select="rerun", use_container_width=True,
        config=_CHART_CONFIG,
    )
    return _box_to_roi(_selection_box(state), image_2d.shape)


# ---------------------------------------------------------------------------
# ROI picker: choose the image, draw or type the box, remember it
# ---------------------------------------------------------------------------
# Session-state layout, all under ``f"{key}__<name>"``:
#   roi         the remembered ROI tuple (or None). Plain state rather than a
#               widget key, so it outlives the widgets: it survives new uploads,
#               switching the region away and back, and visiting another tool.
#   roi_files   the file names the ROI was set against, to say when it is reused.
#   nonce       bumped on every ROI change to give the chart a fresh key, which
#               drops Plotly's own leftover selection rectangle.
#   x0 x1 y0 y1 the coordinate inputs; fields_for records what they were last
#               filled from, so they follow the ROI without eating a typed edit.
def _k(key, name):
    return f"{key}__{name}"


def _remember_roi(key, roi, names=()):
    ss = st.session_state
    ss[_k(key, "roi")] = roi
    ss[_k(key, "roi_files")] = tuple(names)
    ss[_k(key, "nonce")] = ss.get(_k(key, "nonce"), 0) + 1


def _forget_roi(key):
    _remember_roi(key, None)


def remembered_roi(key):
    """The ROI last set through :func:`roi_picker` under ``key``, or None."""
    return st.session_state.get(_k(key, "roi"))


def roi_picker(names, load_image, key, *, cmap="gray", log=False,
               flip_display=True):
    """Full custom-region panel; returns the ROI to analyse with, or None.

    ``names`` are the uploaded files the user can choose to draw on and
    ``load_image(name)`` returns that file's 2D analysis array (or None). The
    ROI can be drawn on the chosen image or typed in, and is remembered under
    ``key`` for the rest of the session, so it is offered again unchanged for
    the next set of files.

    The ROI is returned exactly as set, whichever image is shown (slicing clips
    it to each image). None means there is nothing usable yet: nothing drawn,
    or the remembered box misses the image shown altogether.
    """
    ss = st.session_state
    names = list(names)
    roi = remembered_roi(key)

    plot_col, ctrl_col = st.columns([3, 1])

    # --- Which image to draw on ---
    ref_key = _k(key, "ref")
    if ss.get(ref_key) not in names:
        ss.pop(ref_key, None)  # the remembered choice is no longer uploaded
    with ctrl_col:
        ref_name = st.selectbox(
            "Image to draw on", names, key=ref_key,
            help="Only changes which image is shown for drawing. The one ROI "
                 "is applied to every uploaded file.",
        )
        status = st.container()

    image = load_image(ref_name) if ref_name is not None else None
    if image is not None:
        image = np.asarray(image, dtype=float)
        if image.ndim != 2 or image.size == 0:
            image = None

    # --- Coordinate inputs follow the ROI (or the full frame when none is set) ---
    fields = [_k(key, n) for n in ("x0", "x1", "y0", "y1")]
    if roi is not None:
        target = (roi[2], roi[3], roi[0], roi[1])
    elif image is not None:
        target = (0, image.shape[1], 0, image.shape[0])
    else:
        target = (0, 0, 0, 0)
    if ss.get(_k(key, "fields_for")) != target or any(f not in ss for f in fields):
        for f, v in zip(fields, target):
            ss[f] = int(v)
        ss[_k(key, "fields_for")] = target

    with ctrl_col:
        # A form, so a half-typed box never triggers a rerun (or an analysis).
        with st.form(_k(key, "form"), border=False):
            coord_help = (
                "Pixel bounds in full-image coordinates: x is the column, y the "
                "row, and each max is exclusive. They are the roi_col0, "
                "roi_col1, roi_row0 and roi_row1 columns of an exported CSV, so "
                "you can copy them from an earlier analysis."
            )
            c_min, c_max = st.columns(2)
            x0 = c_min.number_input("x min", min_value=0, step=1, key=fields[0],
                                    help=coord_help)
            x1 = c_max.number_input("x max", min_value=0, step=1, key=fields[1])
            y0 = c_min.number_input("y min", min_value=0, step=1, key=fields[2])
            y1 = c_max.number_input("y max", min_value=0, step=1, key=fields[3])
            applied = st.form_submit_button("Apply coordinates",
                                            use_container_width=True)
        if applied:
            typed = _valid_roi(y0, y1, x0, x1)
            if typed is None:
                st.warning(f"Each max must be at least {_MIN_ROI_PX} px above "
                           "its min.")
            elif typed != roi:
                roi = typed
                _remember_roi(key, roi, names)
                ss[_k(key, "fields_for")] = (roi[2], roi[3], roi[0], roi[1])

        st.button("Clear ROI", key=_k(key, "clear"), on_click=_forget_roi,
                  args=(key,), disabled=roi is None, use_container_width=True)

    # --- Drawing surface ---
    with plot_col:
        if image is None:
            st.warning(f"Could not read {ref_name} to draw on. You can still "
                       "type the coordinates.")
        else:
            st.caption("Use the **Box Select** tool (top-right of the plot) to "
                       "drag a rectangle, or type the coordinates on the right. "
                       "Draw again to replace it.")
            fig = _roi_figure(image, cmap=cmap, log=log,
                              flip_display=flip_display, roi=roi, ticks=True)
            state = st.plotly_chart(
                fig, key=f"{_k(key, 'chart')}_{ss.get(_k(key, 'nonce'), 0)}",
                on_select="rerun", use_container_width=True, config=_CHART_CONFIG,
            )
            box = _selection_box(state)
            drawn = _box_to_roi(box, image.shape)
            if drawn is not None and drawn != roi:
                # Store it and start the run over, so the outline and the
                # coordinate inputs (already built this run) show the new box.
                _remember_roi(key, drawn, names)
                st.rerun()
            if box is not None and drawn is None:
                st.caption(f"That box is under {_MIN_ROI_PX} px on a side; "
                           "draw a larger one.")

    # --- What will be used ---
    # The ROI goes to the analysis exactly as set: which image happens to be
    # shown must not change the result for the other files, and slicing clips
    # it to each image anyway. It is only withheld when it misses the image
    # shown altogether, where there would be nothing to analyse.
    usable = roi
    with status:
        if roi is None:
            st.caption("No ROI set yet.")
        else:
            row0, row1, col0, col1 = roi
            note = (f"**ROI** x {col0} to {col1}, y {row0} to {row1} "
                    f"({col1 - col0} × {row1 - row0} px)")
            if ss.get(_k(key, "roi_files")) != tuple(names):
                note += ", carried over from your earlier files"
            st.caption(note)
            if image is not None:
                H, W = image.shape
                inside = clip_roi(roi, image.shape)
                if inside is None:
                    usable = None
                    st.warning(f"This ROI lies outside the image shown "
                               f"({W} × {H} px). Draw or type a new one.")
                elif inside != roi:
                    st.warning(f"This ROI runs past the image shown ({W} × {H} "
                               f"px). On images this size only x {inside[2]} to "
                               f"{inside[3]}, y {inside[0]} to {inside[1]} is "
                               "analysed.")
    return usable


def roi_columns(roi):
    """Return the ROI-coordinate columns as a dict for stamping onto a df."""
    if roi is None:
        return {c: np.nan for c in ROI_COLUMNS}
    row0, row1, col0, col1 = roi
    return {"roi_row0": row0, "roi_row1": row1, "roi_col0": col0, "roi_col1": col1}


def stamp_roi(df, roi):
    """Add ROI-coordinate columns to ``df`` in place and return it."""
    if df is None:
        return df
    for col, val in roi_columns(roi).items():
        df[col] = val
    return df
