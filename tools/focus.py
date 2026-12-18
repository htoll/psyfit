"""Focus check shared by the PSF-fitting tools (widefield and confocal).

A frame taken out of focus has wider PSFs than the frames it was uploaded with,
so its particles look dimmer at the peak, fewer of them are detected, and their
fits are less reliable. This module compares the fitted PSF width (FWHM) of
every frame in one upload and flags the frames that are clearly wider than the
rest, so the user can leave them out.

How a frame is judged
---------------------
* Each fitted PSF has a FWHM, ``2.355 * (sigx_fit + sigy_fit) / 2`` (the fits
  store sigma in µm; widths are reported in nm).
* A frame's width is the median FWHM of its PSFs. Frames with fewer than
  ``MIN_PSFS`` PSFs are not judged: one aggregate would decide the answer.
* The upload's typical width is the median over the judged frames (the lower of
  the two middle frames when their number is even: defocus only ever widens a
  PSF, so the sharper one is the better reference).
* A frame is flagged when it is more than ``tolerance_pct`` wider than typical.
  Real in-focus uploads scatter by 2-9 % from frame to frame and clearly soft
  frames sit 17 % or more above the rest, hence the 15 % default.

Channels (the MCL quadrants, UCNP and dye images) are handled with ``groups``.
They have different PSF widths, and they do not share a focal plane: a frame can
be sharp in the NIR quadrant and soft in the blue one. So each channel of a
frame is compared with the same channel of the other frames, and the frame is
judged on its worst channel (of those with enough PSFs).

Nothing here knows about a particular tool. A tool passes ``{frame name: fit
table}`` to :func:`focus_check`, which draws the report and returns the names
the user chose to ignore.
"""

import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# FWHM of a Gaussian = 2 * sqrt(2 ln 2) * sigma
SIGMA_TO_FWHM = 2.0 * float(np.sqrt(2.0 * np.log(2.0)))

DEFAULT_TOLERANCE_PCT = 15.0
MIN_PSFS = 3          # PSFs a frame needs before its width is trusted
MIN_FRAMES = 2        # judged frames an upload needs before anything is flagged

IN_FOCUS = "in focus"
OUT_OF_FOCUS = "out of focus"
TOO_FEW = "too few PSFs"
NO_PSFS = "no PSFs"

# Marks: blue for the series, the reserved "critical" red (with its own marker
# shape and legend entry) for flagged frames, gray rings for frames not judged.
_STYLE = {
    IN_FOCUS: dict(color="#257de0", symbol="circle", size=10),
    OUT_OF_FOCUS: dict(color="#dc3c3d", symbol="diamond", size=12),
    TOO_FEW: dict(color="#8c8c8c", symbol="circle-open", size=10),
}
_REFERENCE_LINE = "#8c8c8c"


# ---------------------------------------------------------------------------
# Numbers
# ---------------------------------------------------------------------------
def psf_fwhm_nm(df):
    """FWHM (nm) of every fitted PSF in ``df``, one value per row (NaN if unknown)."""
    if df is None or len(df) == 0 or "sigx_fit" not in df.columns or "sigy_fit" not in df.columns:
        return np.array([], dtype=float)
    sigma_um = 0.5 * (pd.to_numeric(df["sigx_fit"], errors="coerce").to_numpy(dtype=float)
                      + pd.to_numeric(df["sigy_fit"], errors="coerce").to_numpy(dtype=float))
    return SIGMA_TO_FWHM * sigma_um * 1000.0


def by_column(column, prefix=""):
    """Group PSFs by a column of the fit table (e.g. ``"quadrant"``)."""
    def labels(_name, df):
        if column not in df.columns:
            return None
        return np.array([f"{prefix}{value}" for value in df[column]], dtype=object)
    return labels


def by_quadrant(processed):
    """Group PSFs by the image quadrant they sit in.

    For fits made on a whole MCL frame, whose four quadrants are four emission
    channels. ``processed`` is ``{name: {"image": ...}}``. Quadrants are numbered
    as in the tools' Region menus (1 and 2 on top, as displayed).
    """
    def labels(name, df):
        image = (processed.get(name) or {}).get("image")
        if image is None or "x_pix" not in df.columns or "y_pix" not in df.columns:
            return None
        h, w = np.shape(image)[:2]
        top = df["y_pix"].to_numpy(dtype=float) >= h / 2.0
        right = df["x_pix"].to_numpy(dtype=float) >= w / 2.0
        number = np.where(top, 1, 3) + right.astype(int)
        return np.array([f"quadrant {n}" for n in number], dtype=object)
    return labels


def by_frame(mapping):
    """Group whole frames, e.g. ``{name: "UCNP" or "dye"}``."""
    def labels(name, _df):
        return mapping.get(name)
    return labels


def _group_labels(groups, name, df, n):
    labels = groups(name, df) if (groups is not None and n) else None
    if labels is None:
        return np.full(n, "", dtype=object)
    if np.ndim(labels) == 0:
        return np.full(n, str(labels), dtype=object)
    labels = np.asarray(labels).astype(str).astype(object)
    return labels if labels.size == n else np.full(n, "", dtype=object)


def _lower_median(values):
    values = np.sort(np.asarray(values, dtype=float))
    return float(values[(values.size - 1) // 2])


def assess(frames, tolerance_pct=DEFAULT_TOLERANCE_PCT, min_psfs=MIN_PSFS, groups=None):
    """Compare the PSF width of every frame in one upload.

    ``frames`` maps a frame name to its fit table (``sigx_fit``/``sigy_fit`` in
    µm). ``groups`` is an optional ``(name, df) -> labels`` callable (see
    :func:`by_column`, :func:`by_quadrant`, :func:`by_frame`).

    Returns a dict with

    ``table``      one row per frame: ``frame``, ``n_psfs``, ``fwhm_nm`` (median),
                   ``vs_typical_pct`` (how much wider than typical), ``group``
                   (the channel those two describe: the frame's worst one) and
                   ``status``
    ``flagged``    names of the out-of-focus frames, in upload order
    ``typical_nm`` the upload's typical FWHM, or None when there are several
                   channels (each then has its own) or no PSFs at all
    ``grouped``    whether the PSFs fall in more than one channel
    ``judged``     whether enough frames had enough PSFs to compare
    """
    per_frame = {}
    for name, df in frames.items():
        width = psf_fwhm_nm(df)
        group = _group_labels(groups, name, df, width.size)
        ok = np.isfinite(width) & (width > 0)
        per_frame[name] = (width[ok], group[ok])

    # Typical width of each group: the median over frames of that group's
    # per-frame median, from well-populated frames when there are enough.
    group_names = sorted({g for _w, grp in per_frame.values() for g in grp})
    typical = {}
    for g in group_names:
        medians, counts = [], []
        for width, group in per_frame.values():
            mine = width[group == g]
            if mine.size:
                medians.append(np.median(mine))
                counts.append(mine.size)
        medians, counts = np.asarray(medians), np.asarray(counts)
        well_populated = medians[counts >= min_psfs]
        typical[g] = _lower_median(well_populated if well_populated.size >= MIN_FRAMES else medians)

    rows = []
    for name, (width, group) in per_frame.items():
        if width.size == 0:
            rows.append((name, 0, np.nan, np.nan, "", NO_PSFS))
            continue
        # Judge the frame on its widest channel among those with enough PSFs.
        worst = None
        for g in sorted(set(group)):
            mine = width[group == g]
            if mine.size >= min_psfs:
                median = float(np.median(mine))
                if worst is None or median / typical[g] > worst[0]:
                    worst = (median / typical[g], median, g)
        if worst is None:
            # Too few PSFs in any one channel: describe the frame, don't judge it.
            relative = float(np.median(width / np.array([typical[g] for g in group])))
            rows.append((name, int(width.size), float(np.median(width)),
                         100.0 * (relative - 1.0), "", TOO_FEW))
        else:
            rows.append((name, int(width.size), worst[1], 100.0 * (worst[0] - 1.0),
                         worst[2], IN_FOCUS))
    table = pd.DataFrame(
        rows, columns=["frame", "n_psfs", "fwhm_nm", "vs_typical_pct", "group", "status"])

    judged = int((table["status"] == IN_FOCUS).sum()) >= MIN_FRAMES
    if judged:
        wide = (table["status"] == IN_FOCUS) & (table["vs_typical_pct"] > float(tolerance_pct))
        table.loc[wide, "status"] = OUT_OF_FOCUS

    return {
        "table": table,
        "flagged": table.loc[table["status"] == OUT_OF_FOCUS, "frame"].tolist(),
        "typical_nm": typical[group_names[0]] if len(group_names) == 1 else None,
        "grouped": len(group_names) > 1,
        "judged": judged,
        "tolerance_pct": float(tolerance_pct),
    }


# ---------------------------------------------------------------------------
# Helpers for the tools
# ---------------------------------------------------------------------------
def frames_of(processed):
    """``{name: {"df": ...}}`` (what the tools keep per file) -> ``{name: df}``."""
    return {name: (bundle or {}).get("df") for name, bundle in (processed or {}).items()}


def keep(processed, ignored):
    """``processed`` without the ignored frames."""
    if not ignored:
        return processed
    return {name: bundle for name, bundle in processed.items() if name not in ignored}


def drop_rows(df, ignored, column):
    """Rows of a pooled table that don't belong to an ignored frame.

    ``column`` holds the frame's file name, or its stem (the widefield tools
    store ``file_stem``); both are matched.
    """
    if df is None or not ignored or column not in getattr(df, "columns", ()):
        return df
    keys = set(ignored) | {os.path.splitext(name)[0] for name in ignored}
    return df[~df[column].isin(keys)].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def _short_labels(names):
    """Axis labels: what is left of each name after the part they all share."""
    stems = [os.path.splitext(str(name))[0] for name in names]
    prefix = os.path.commonprefix(stems) if len(stems) > 1 else ""
    cut = max(prefix.rfind(sep) for sep in "_- .") + 1
    labels = [stem[cut:] or stem for stem in stems]
    if len(set(labels)) < len(labels) or max(len(label) for label in labels) > 14:
        labels = [str(i + 1) for i in range(len(names))]
    return labels


def _figure(result, frame_word):
    table = result["table"]
    grouped = result["grouped"]
    y_col = "vs_typical_pct" if grouped else "fwhm_nm"
    labels = _short_labels(table["frame"].tolist())
    position = np.arange(1, len(table) + 1)

    fig = go.Figure()
    for status, style in _STYLE.items():
        rows = np.flatnonzero((table["status"] == status).to_numpy())
        if rows.size == 0:
            continue
        sub = table.iloc[rows]
        fig.add_trace(go.Scatter(
            x=position[rows], y=sub[y_col], mode="markers", name=status,
            marker=dict(color=style["color"], symbol=style["symbol"], size=style["size"],
                        line=dict(color=style["color"], width=2)),
            customdata=sub[["frame", "fwhm_nm", "vs_typical_pct", "n_psfs", "group"]].to_numpy(dtype=object),
            hovertemplate=("<b>%{customdata[0]}</b><br>"
                           + ("%{customdata[4]}: " if grouped else "")
                           + "FWHM %{customdata[1]:.0f} nm"
                           "<br>%{customdata[2]:+.0f}% vs typical"
                           "<br>%{customdata[3]} PSFs in the frame<extra>" + status + "</extra>"),
        ))

    if result["judged"]:
        tol = result["tolerance_pct"]
        typical = 0.0 if grouped else result["typical_nm"]
        limit = tol if grouped else result["typical_nm"] * (1.0 + tol / 100.0)
        typical_text = "typical" if grouped else f"typical<br>{typical:.0f} nm"
        limit_text = f"limit<br>+{tol:g}%" if grouped else f"limit<br>{limit:.0f} nm"
        # Labelled in the right margin, where no point can sit under the text.
        for y, text in ((typical, typical_text), (limit, limit_text)):
            fig.add_hline(y=y, line_width=1, line_color=_REFERENCE_LINE,
                          annotation_text=text, annotation_position="right",
                          annotation_font_size=12, annotation_align="left")

    few_ticks = len(table) <= 40
    fig.update_layout(
        height=320, margin=dict(l=10, r=80, t=40, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        hovermode="closest",
        xaxis=dict(title=frame_word.capitalize(), showgrid=False, zeroline=False,
                   automargin=True,
                   tickmode="array" if few_ticks else "auto",
                   tickvals=position if few_ticks else None,
                   ticktext=labels if few_ticks else None,
                   range=[0.4, len(table) + 0.6]),
        yaxis=dict(title="Widest channel vs typical (%)" if grouped else "Median PSF FWHM (nm)",
                   zeroline=False, automargin=True),
    )
    return fig


def _listing(table, limit=6):
    """"`name` (354 nm, +19%), ..." for the flagged frames."""
    flagged = table[table["status"] == OUT_OF_FOCUS]
    parts = [f"`{row.frame}` ({row.group + ': ' if row.group else ''}"
             f"{row.fwhm_nm:.0f} nm, {row.vs_typical_pct:+.0f}%)"
             for row in flagged.head(limit).itertuples()]
    if len(flagged) > limit:
        parts.append(f"and {len(flagged) - limit} more (listed in the details)")
    return ", ".join(parts)


def focus_check(frames, *, key, groups=None, frame_word="frame",
                ignore_help="Leaves their PSFs out of the results below."):
    """Draw the focus report for one upload and return the frames to ignore.

    ``frames`` is ``{name: fit table}`` in upload order; ``key`` namespaces the
    widgets (one per tool). The returned set is empty unless frames were flagged
    and the user ticked the *Ignore out-of-focus frames* box.
    """
    frames = {name: df for name, df in (frames or {}).items()}
    if len(frames) < MIN_FRAMES:
        return set()

    # The summary sits above the details, but depends on the tolerance set
    # inside them, so its slot is reserved first and filled afterwards.
    summary = st.container()
    with st.expander("Focus check details"):
        tolerance = st.number_input(
            f"Flag {frame_word}s whose PSFs are wider than typical by more than (%)",
            min_value=1.0, max_value=200.0, value=DEFAULT_TOLERANCE_PCT, step=1.0,
            format="%g", key=f"{key}_tol",
            help="Each frame's PSF width is the median FWHM of its fitted PSFs. "
                 "It is compared with the typical frame of this upload. In-focus "
                 "uploads usually vary by less than 10% from frame to frame.",
        )
        result = assess(frames, tolerance, groups=groups)
        table = result["table"]
        if table["n_psfs"].sum() > 0:
            st.plotly_chart(_figure(result, frame_word), key=f"{key}_chart",
                            config={"displaylogo": False})
        shown = table if groups is not None else table.drop(columns="group")
        st.dataframe(
            shown.rename(columns={
                "frame": frame_word.capitalize(), "n_psfs": "PSFs",
                "fwhm_nm": "Median FWHM (nm)", "vs_typical_pct": "vs typical (%)",
                "group": "Judged on", "status": "Focus"}),
            hide_index=True,
            column_config={
                "Median FWHM (nm)": st.column_config.NumberColumn(format="%.0f"),
                "vs typical (%)": st.column_config.NumberColumn(format="%+.0f"),
            },
        )
        st.caption(
            f"FWHM = 2.355 × the mean of each PSF's fitted σx and σy. {frame_word.capitalize()}s "
            f"with fewer than {MIN_PSFS} PSFs are not judged."
            + (f" Each channel is compared with the same channel of the other {frame_word}s, "
               f"and a {frame_word} is judged on its widest channel with {MIN_PSFS} or more PSFs."
               if groups is not None else ""))

    flagged = result["flagged"]
    n_frames = len(table)
    not_judged = int(table["status"].isin([TOO_FEW, NO_PSFS]).sum())
    if result["typical_nm"] is not None:
        typical_frame = f"this upload's typical {frame_word} ({result['typical_nm']:.0f} nm FWHM)"
        typical_width = f"the typical PSF width ({result['typical_nm']:.0f} nm FWHM)"
    else:
        typical_frame = f"the same channel in this upload's typical {frame_word}"
        typical_width = "the typical PSF width of each channel"
    ignore = False
    with summary:
        if not result["judged"]:
            st.caption(
                f"Focus check: not enough PSFs to compare {frame_word}s (it needs "
                f"{MIN_PSFS} or more fitted PSFs in at least {MIN_FRAMES} {frame_word}s).")
        elif flagged:
            look = "looks" if len(flagged) == 1 else "look"
            st.warning(
                f"**Focus check:** {len(flagged)} of {n_frames} {frame_word}s {look} out of "
                f"focus, with PSFs more than {tolerance:g}% wider than {typical_frame}: "
                f"{_listing(table)}.")
            ignore = st.checkbox(f"Ignore out-of-focus {frame_word}s", value=False,
                                 key=f"{key}_ignore", help=ignore_help)
        else:
            st.caption(
                f"Focus check: no out-of-focus {frame_word}s. All {n_frames - not_judged} "
                f"checked are within {tolerance:g}% of {typical_width}."
                + (f" {not_judged} had too few PSFs to check." if not_judged else ""))
    return set(flagged) if ignore else set()
