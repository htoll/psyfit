"""
Blinking: ON/OFF analysis of UCNP movies (Streamlit page).

Takes .sif movies of immobilised particles from the MCL (four emission
channels on one frame) or the Nikon (an image plus a spectrally dispersed copy)
and reports, per particle and per channel, the duty cycle, the brightness while
ON, time-integrated brightness and every ON event, following the blinking
analysis of Mandal, Toll, Ma et al., Nat. Nanotechnol. 21, 1297 (2026). It also
renders videos: the merged field, one particle's channels side by side, and on
the Nikon one particle with its spectrum frame by frame.

The numerical work is in tools/blinking_core.py and the video rendering in
tools/blinking_video.py; this module is the page.
"""
from __future__ import annotations

import inspect
import io
import json
import os
import re
import tempfile
import threading
import time
import zipfile
from collections import OrderedDict
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from scipy.spatial import cKDTree

from tools import blinking_core as bc
from tools import blinking_video as bv
from tools import mcl_merge as mm
from utils import file_uploader_with_clear

MCL = "MCL (four channels)"
NIKON = "Nikon (image + spectrum)"
SRC_UPLOAD = "Upload"
SRC_PATH = "Path on the PsyFit computer"
MCL_PIX_UM = mm.MCL_PIX_UM
NIKON_PIX_UM = 0.107

# Channel colours for plots on the white page: each keeps its name (NIR, having
# none, is a wine "past red") and the set passes the colour-vision checks on
# every pair (worst pair dE 9.6 under protan/deutan simulation, OKLab x100;
# 25 for normal vision; all at least 3:1 against white).
PLOT_COLORS = {"Blue": "#3d7efc", "Green": "#017f31", "Red": "#e31705", "NIR": "#8a1586",
               bc.NIKON_CHANNEL: "#3d7efc"}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
NEUTRAL = "#5b6470"
_CONFIG = {"displaylogo": False}
# Full-width elements: newer Streamlit spells it width="stretch" and is retiring
# use_container_width; older versions only know the latter.
_STRETCH = ({"width": "stretch"} if "width" in inspect.signature(st.plotly_chart).parameters
            else {"use_container_width": True})

SECTIONS = ("Field", "All particles", "One particle", "Field video", "Downloads")
PID_KEY = "blink_selected_particle"       # the particle picked, across sections
_TMP_DIR = os.path.join(tempfile.gettempdir(), "psyfit_blinking")
_TMP_MAX_AGE_S = 12 * 3600
MIN_MOVIE_FRAMES = 20


# ---------------------------------------------------------------------------
# Inputs: uploads are written to disk once so the movie can be read lazily
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Source:
    label: str
    path: str
    key: tuple        # identifies the file's contents for the caches


def _safe(name):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(name))[-120:]


def _purge_tmp():
    """Remove spilled uploads nobody has touched for a while."""
    try:
        now = time.time()
        for name in os.listdir(_TMP_DIR):
            path = os.path.join(_TMP_DIR, name)
            if now - os.path.getmtime(path) > _TMP_MAX_AGE_S:
                try:
                    os.remove(path)
                except OSError:
                    pass                  # still open in another session
    except OSError:
        pass


def _spill(uploaded):
    """Path of an uploaded file on disk (sif_parser needs a real file)."""
    os.makedirs(_TMP_DIR, exist_ok=True)
    ident = getattr(uploaded, "file_id", None) or f"{uploaded.size}"
    path = os.path.join(_TMP_DIR, f"{_safe(ident)}_{_safe(uploaded.name)}")
    if os.path.exists(path) and os.path.getsize(path) == uploaded.size:
        try:
            os.utime(path)                # in use: keep it
        except OSError:
            pass
        return path
    part = path + ".part"
    with open(part, "wb") as fh:
        fh.write(uploaded.getbuffer())
    os.replace(part, path)
    return path


def _upload_sources(files):
    return [Source(f.name, _spill(f),
                   ("upload", getattr(f, "file_id", None) or f.name, int(f.size)))
            for f in files or []]


def _expand_paths(text, min_bytes=0):
    """Files named in ``text`` (one path per line); a folder stands for the
    .sif files directly inside it. Returns ``(paths, problems)``."""
    paths, problems = [], []
    for line in (text or "").splitlines():
        p = line.strip().strip('"').strip("'")
        if not p:
            continue
        if os.path.isdir(p):
            found = sorted(os.path.join(p, n) for n in os.listdir(p) if n.lower().endswith(".sif"))
            found = [f for f in found if os.path.getsize(f) >= min_bytes]
            if not found:
                problems.append(f"No matching .sif files in {p}")
            paths.extend(found)
        elif os.path.isfile(p):
            if p.lower().endswith(".sif"):
                paths.append(p)
            else:
                problems.append(f"Not a .sif file: {p}")
        else:
            problems.append(f"Not found: {p}")
    return list(dict.fromkeys(paths)), problems


def _path_sources(paths):
    out = []
    for p in paths:
        stt = os.stat(p)
        out.append(Source(os.path.basename(p), p, ("path", p, int(stt.st_size), int(stt.st_mtime_ns))))
    return out


@st.cache_resource(max_entries=32, show_spinner=False)
def _movie(key, _path):
    return bc.open_movie(_path)


# The passes over a whole movie report progress, and a function cached by
# st.cache_data may not update a progress bar created outside it (the cache
# replays the function's Streamlit calls on a hit and cannot find the bar). So
# those results are kept in a small cache of our own. It is emptied whenever
# st.cache_data is cleared (the server does that when memory runs high): the
# epoch below is itself cached there, so it changes on a clear.
_MEMO, _MEMO_LOCK, _MEMO_STATE = OrderedDict(), threading.Lock(), {"epoch": None}


@st.cache_data(show_spinner=False)
def _cache_epoch():
    return time.time_ns()


def _memo(name, key, compute, max_entries=24):
    """``compute()`` once per ``(name, key)``. The value is shared between
    sessions and must be treated as read-only."""
    epoch, k = _cache_epoch(), (name, key)
    with _MEMO_LOCK:
        if _MEMO_STATE["epoch"] != epoch:
            _MEMO.clear()
            _MEMO_STATE["epoch"] = epoch
        if k in _MEMO:
            _MEMO.move_to_end(k)
            return _MEMO[k]
    value = compute()
    with _MEMO_LOCK:
        _MEMO[k] = value
        while sum(1 for n, _ in _MEMO if n == name) > max_entries:
            del _MEMO[next(kk for kk in _MEMO if kk[0] == name)]
    return value


def _projections(key, path, progress=None):
    return _memo("projections", key,
                 lambda: bc.projections(_movie(key, path).frames, progress=progress))


@st.cache_data(max_entries=64, show_spinner=False)
def _first_frame_pps(key, _path):
    mv = _movie(key, _path)
    return np.asarray(mv.frames[0], dtype=np.float32) * mv.cps_factor


# ---------------------------------------------------------------------------
# Measurement: everything up to the traces
# ---------------------------------------------------------------------------
def _measure_mcl(key, path, channels, reference, reg_key, reg_splits, refine, det, ap,
                 correct_ap, progress=None):
    return _memo("measure", (key, channels, reference, reg_key, refine, det, ap, correct_ap),
                 lambda: _do_measure_mcl(key, path, channels, reference, reg_splits, refine,
                                         det, ap, correct_ap, progress), max_entries=12)


def _do_measure_mcl(key, _path, channels, reference, _reg_splits, refine, det, ap,
                    correct_ap, _progress=None):
    mv = _movie(key, _path)
    proj = _projections(key, _path, _progress)
    regions = {ch: reg for ch, reg in bc.mcl_regions(mv.shape).items() if ch in channels}
    sp_mean, sp_peak = bc.split(proj["mean"], regions), bc.split(proj["peak"], regions)
    mode = mm.REG_IMAGE if _reg_splits else mm.REG_AUTO
    regs, mats = bc.register_mcl(_reg_splits, sp_mean, reference, channels, mode, refine)
    k, min_distance, use_peak = det
    images = [sp_mean] + ([sp_peak] if use_peak else [])
    parts = bc.find_particles(images, mats, channels, k=k, min_distance=min_distance)
    aperture = bc.Aperture(*ap)
    n_detected = len(parts)
    parts = parts.take(np.flatnonzero(
        bc.inside_all(parts.ch_xy, regions, channels, aperture.half + 1)))
    ph = bc.photometry(mv.frames, parts, regions, proj["mean"], aperture, mv.cps_factor,
                       correct_aperture=correct_ap, progress=_progress)
    return {"ref_xy": parts.ref_xy, "ch_xy": parts.ch_xy, "detected": parts.detected,
            "n_detected": n_detected, "mats": mats,
            "reg_table": mm.registration_table(regs, MCL_PIX_UM),
            "unregistered": [ch for ch in channels if regs[ch].method == "identity"], **ph}


def _nikon_region(shape, calibration):
    """Where to look for particles on the displayed (flipped) Nikon frame: the
    area the calibration grid covers, or the old fixed corner without one."""
    H, W = shape
    if calibration:
        grid = np.array([v[1] for v in calibration.values()], dtype=float)
        x0, y0 = np.floor(grid.min(axis=0) - 8).astype(int)
        x1, y1 = np.ceil(grid.max(axis=0) + 8).astype(int)
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
        return bc.Region(bc.NIKON_CHANNEL, int(y0), int(x0), int(y1 - y0), int(x1 - x0)), grid
    side = min(280, H, W)
    return bc.Region(bc.NIKON_CHANNEL, 0, 0, side, side), None


def _measure_nikon(key, path, cal_key, calibration, det, ap, correct_ap, progress=None):
    return _memo("measure", (key, "nikon", cal_key, det, ap, correct_ap),
                 lambda: _do_measure_nikon(key, path, calibration, det, ap, correct_ap,
                                           progress), max_entries=12)


def _do_measure_nikon(key, _path, _calibration, det, ap, correct_ap, _progress=None):
    mv = _movie(key, _path)
    proj = _projections(key, _path, _progress)
    mean_f = np.ascontiguousarray(proj["mean"][::-1])
    peak_f = np.ascontiguousarray(proj["peak"][::-1])
    frames = mv.frames[:, ::-1, :]
    region, grid = _nikon_region(mv.shape, _calibration)
    channels = (bc.NIKON_CHANNEL,)
    regions = {bc.NIKON_CHANNEL: region}
    mats = {bc.NIKON_CHANNEL: np.eye(3)}
    k, min_distance, use_peak = det
    images = [bc.split(mean_f, regions)] + ([bc.split(peak_f, regions)] if use_peak else [])
    parts = bc.find_particles(images, mats, channels, k=k, min_distance=min_distance)
    n_detected = len(parts)
    aperture = bc.Aperture(*ap)
    ok = bc.inside_all(parts.ch_xy, regions, channels, aperture.half + 1)
    if grid is not None and len(parts):
        spacing = np.median(cKDTree(grid).query(grid, k=2)[0][:, 1])
        gxy = parts.ref_xy + [region.col0, region.row0]
        ok &= cKDTree(grid).query(gxy)[0] <= 1.5 * spacing      # inside the calibrated grid
    parts = parts.take(np.flatnonzero(ok))
    ph = bc.photometry(frames, parts, regions, mean_f, aperture, mv.cps_factor,
                       correct_aperture=correct_ap, progress=_progress)
    return {"ref_xy": parts.ref_xy, "ch_xy": parts.ch_xy, "detected": parts.detected,
            "n_detected": n_detected, "mats": mats, "reg_table": [], "unregistered": [],
            "region": (region.row0, region.col0, region.h, region.w), **ph}


@st.cache_data(max_entries=24, show_spinner=False)
def _analyze(measure_key, _traces, _blank, channels, k, mode, spikes, cycle_s, exposure_s):
    return bc.analyze_traces(_traces, _blank, channels, k=k, mode=mode, spikes=spikes,
                             cycle_s=cycle_s, exposure_s=exposure_s)


@st.cache_data(max_entries=64, show_spinner=False)
def _spectra(key, _path, cal_key, _calibration, _fits, xy):
    mv = _movie(key, _path)
    xs, ys, wl = bc.spectral_geometry(xy, _calibration, _fits)
    spectra, strip = bc.extract_spectra(mv.frames[:, ::-1, :], xs, ys)
    return xs, ys, wl, spectra * mv.cps_factor, strip * mv.cps_factor


# ---------------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------------
def _style(fig, height=None, legend=False):
    fig.update_layout(template="simple_white", font=dict(color=INK, size=12),
                      margin=dict(l=10, r=10, t=40, b=10), paper_bgcolor="white",
                      plot_bgcolor="white", showlegend=legend, height=height,
                      legend=dict(orientation="h", yanchor="bottom", y=1.04, x=0,
                                  font=dict(color=INK2)), bargap=0.08)
    fig.update_xaxes(showgrid=False, linecolor=AXIS, tickcolor=AXIS, ticks="outside",
                     tickfont=dict(color=INK2), title_font=dict(color=INK2, size=12))
    fig.update_yaxes(showgrid=True, gridcolor=GRID, gridwidth=1, linecolor=AXIS, tickcolor=AXIS,
                     zeroline=False, tickfont=dict(color=INK2),
                     title_font=dict(color=INK2, size=12))
    fig.update_annotations(font=dict(color=INK, size=13))
    return fig


def _show(fig, key=None, **kw):
    return st.plotly_chart(fig, **_STRETCH, config=_CONFIG, key=key, **kw)


def _fmt(v, digits=3):
    if v is None or not np.isfinite(v):
        return "-"
    return f"{v:.{digits}g}"


def _histograms(df, col, channels, *, edges, xlabel, log_x=False, ylabel="Particles",
                title_stat="mean"):
    """One histogram per channel, shared y axis, the channel named in each title."""
    titles = []
    for ch in channels:
        v = df.loc[df["channel"] == ch, col].dropna()
        stat = v.mean() if title_stat == "mean" else v.median()
        titles.append(f"{ch}<br><span style='font-size:11px;color:{INK2}'>{title_stat} "
                      f"{_fmt(stat)} · n {len(v)}</span>")
    fig = make_subplots(rows=1, cols=len(channels), shared_yaxes=True, subplot_titles=titles,
                        horizontal_spacing=0.035)
    for j, ch in enumerate(channels, start=1):
        v = df.loc[df["channel"] == ch, col].dropna().to_numpy(dtype=float)
        if log_x:
            v = np.log10(v[v > 0])
        counts, e = np.histogram(v, bins=edges)
        lo, hi = (10 ** e[:-1], 10 ** e[1:]) if log_x else (e[:-1], e[1:])
        fig.add_trace(go.Bar(
            x=(e[:-1] + e[1:]) / 2, y=counts, width=np.diff(e) * 0.92,
            marker=dict(color=PLOT_COLORS.get(ch, NEUTRAL), line=dict(width=0)),
            customdata=np.column_stack([lo, hi]),
            hovertemplate="%{customdata[0]:.3g} to %{customdata[1]:.3g}<br>%{y} "
                          + ylabel.lower() + "<extra>" + ch + "</extra>"), row=1, col=j)
        if log_x:
            ticks = _log_ticks(e[0], e[-1])
            fig.update_xaxes(tickvals=np.log10(ticks), ticktext=[_compact(v) for v in ticks],
                             row=1, col=j)
        fig.update_xaxes(title_text=xlabel, row=1, col=j)
    fig.update_yaxes(title_text=ylabel, row=1, col=1)
    return _style(fig, height=300)


def _log_ticks(lo, hi):
    """Round tick values (1, 2, 5 per decade, thinned to decades when crowded)
    between ``10**lo`` and ``10**hi``."""
    decades = np.arange(np.floor(lo), np.ceil(hi) + 1)
    for steps in ((1, 2, 5), (1,)):
        ticks = np.array([m * 10.0 ** d for d in decades for m in steps])
        ticks = ticks[(np.log10(ticks) >= lo - 1e-9) & (np.log10(ticks) <= hi + 1e-9)]
        if len(ticks) <= 7:
            break
    return ticks


def _compact(v):
    for scale, suffix in ((1e9, "G"), (1e6, "M"), (1e3, "k")):
        if abs(v) >= scale:
            return f"{v / scale:g}{suffix}"
    return f"{v:g}"


def _log_edges(values, n=30):
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v) & (v > 0)]
    if len(v) < 2:
        return np.linspace(0, 1, n + 1)
    lo, hi = np.log10(np.percentile(v, 0.5)), np.log10(v.max())
    if not hi > lo:
        lo, hi = lo - 0.5, hi + 0.5
    return np.linspace(np.floor(lo * 4) / 4, np.ceil(hi * 4) / 4, n + 1)


def _strip_means(df, specs, channels):
    """Per-particle values as faint dots with the mean and SD on top, one panel
    per quantity. ``specs`` is a list of (column, title)."""
    fig = make_subplots(rows=1, cols=len(specs), subplot_titles=[t for _, t in specs],
                        horizontal_spacing=0.07)
    rng = np.random.default_rng(0)
    for j, (col, _title) in enumerate(specs, start=1):
        for i, ch in enumerate(channels):
            v = df.loc[df["channel"] == ch, col].dropna().to_numpy(dtype=float)
            if not len(v):
                continue
            color = PLOT_COLORS.get(ch, NEUTRAL)
            fig.add_trace(go.Scatter(
                x=i + rng.uniform(-0.2, 0.2, len(v)), y=v, mode="markers",
                marker=dict(size=4, color=color, opacity=0.3), hoverinfo="skip"), row=1, col=j)
            sd = float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
            fig.add_trace(go.Scatter(
                x=[i], y=[v.mean()], mode="markers",
                marker=dict(size=10, color=color, line=dict(color="white", width=2)),
                error_y=dict(type="data", array=[sd], color=INK, thickness=1.2, width=5),
                hovertemplate=f"{ch}<br>mean %{{y:.3g}} ± {sd:.3g} (SD)<br>n {len(v)}"
                              "<extra></extra>"), row=1, col=j)
        fig.update_xaxes(tickvals=list(range(len(channels))), ticktext=list(channels),
                         range=[-0.6, len(channels) - 0.4], row=1, col=j)
        fig.update_yaxes(rangemode="tozero", row=1, col=j)
    return _style(fig, height=310)


def _trace_figure(t, traces, on, rows, channels, background=None, height_per=135):
    """One particle: a trace per channel, ON frames shaded, threshold drawn."""
    C = len(channels)
    fig = make_subplots(rows=C, cols=1, shared_xaxes=True, vertical_spacing=0.035)
    for c, ch in enumerate(channels):
        y = np.asarray(traces[c], dtype=float)
        color = PLOT_COLORS.get(ch, NEUTRAL)
        top = float(np.nanmax(y)) if len(y) else 1.0
        bottom = min(0.0, float(np.nanmin(y))) if len(y) else 0.0
        row = rows[c]
        # ON frames: one closed box per ON event (a filled line with gaps would
        # be filled straight across them).
        dt = float(t[1] - t[0]) if len(t) > 1 else 1.0
        bx, by = [], []
        for start, n in zip(*bc.runs(on[c])):
            x0, x1 = t[start] - dt / 2, t[start + n - 1] + dt / 2
            bx += [x0, x0, x1, x1, x0, None]
            by += [bottom, top, top, bottom, bottom, None]
        if bx:
            fig.add_trace(go.Scatter(x=bx, y=by, mode="lines", line=dict(width=0),
                                     fill="toself", fillcolor=_rgba(color, 0.16),
                                     hoverinfo="skip"), row=c + 1, col=1)
        if background is not None:
            fig.add_trace(go.Scatter(x=t, y=background[c], mode="lines",
                                     line=dict(color="#191919", width=0.7), opacity=0.55,
                                     hovertemplate="background %{y:.0f} pps<extra></extra>"),
                          row=c + 1, col=1)
        fig.add_trace(go.Scatter(x=t, y=y, mode="lines", line=dict(color=color, width=1.3),
                                 hovertemplate="%{x:.2f} s<br>%{y:.0f} pps<extra>" + ch + "</extra>"),
                      row=c + 1, col=1)
        thr = row["threshold_pps"]
        fig.add_hline(y=thr, line=dict(color=INK2, width=1), row=c + 1, col=1)
        fig.add_annotation(
            xref="x domain", yref="y domain", x=0.004, y=0.97, xanchor="left", yanchor="top",
            showarrow=False, bgcolor="rgba(255,255,255,0.8)", row=c + 1, col=1,
            text=f"<b>{ch}</b>  {row['state']} · duty cycle {row['duty_cycle']:.3f} · "
                 f"{int(row['n_events'])} events · threshold {thr:.0f} pps")
        fig.update_yaxes(title_text="pps", row=c + 1, col=1)
    fig.update_xaxes(title_text="Time (s)", row=C, col=1)
    fig = _style(fig, height=height_per * C + 70)
    fig.update_annotations(font=dict(color=INK, size=12))
    return fig


def _rgba(hex_color, alpha):
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{alpha})"


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
def _sidebar():
    s = {}
    with st.sidebar:
        st.header("Inputs")
        s["scope"] = st.radio("Microscope", [MCL, NIKON], key="blink_scope",
                              help="MCL: four emission bands in the four quadrants of the "
                                   "frame. Nikon: the image in one corner and a spectrally "
                                   "dispersed copy of it in the opposite one.")
        s["source"] = st.radio(
            "Movies from", [SRC_UPLOAD, SRC_PATH], key="blink_source", horizontal=True,
            help="A 600-frame movie is about 630 MB. Uploading sends it through the browser; "
                 "a path is read where it is, by the computer PsyFit runs on, which is "
                 "quicker for files on the lab drive (the first read of a file that is not "
                 "yet synced to that computer still takes a few minutes).")
        movie_paths, problems = [], []
        if s["source"] == SRC_UPLOAD:
            s["sources"] = _upload_sources(file_uploader_with_clear(
                "Movies (.sif)", key="blink_movies", type=["sif"], accept_multiple_files=True))
        else:
            text = st.text_area("Movie files or a folder, one per line", key="blink_paths",
                                placeholder=r"G:\Shared drives\PengLab_Data_2026\Microscopy\...",
                                help="A folder offers the .sif files inside it that are larger "
                                     "than 20 MB (the movies).")
            found, problems = _expand_paths(text, min_bytes=20e6)
            lines = [ln.strip().strip('"') for ln in (text or "").splitlines() if ln.strip()]
            if any(os.path.isdir(ln) for ln in lines) and found:
                movie_paths = st.multiselect(
                    "Movies to analyse", found, default=found[:1], key="blink_path_pick",
                    format_func=os.path.basename)
            else:
                movie_paths = found
            for msg in problems:
                st.warning(msg)
            s["sources"] = _path_sources(movie_paths)

        if s["scope"] == MCL:
            st.subheader("Channels")
            picked = st.multiselect("Channels to analyse", bc.MCL_CHANNELS,
                                    default=list(bc.MCL_CHANNELS), key="blink_channels")
            s["channels"] = tuple(ch for ch in bc.MCL_CHANNELS if ch in picked)
            if s["source"] == SRC_UPLOAD:
                s["reg_sources"] = _upload_sources(file_uploader_with_clear(
                    "Registration image(s) (.sif), optional", key="blink_reg", type=["sif"],
                    accept_multiple_files=True,
                    help="Single frames of a standard that emits in every channel, taken in "
                         "the same session (several fields are pooled). Without one the "
                         "channels are registered on the movie's own particles, which works "
                         "when enough of them show up in every channel."))
            else:
                reg_text = st.text_area(
                    "Registration image files or a folder, optional", key="blink_reg_paths",
                    help="Single frames of a standard that emits in every channel, from the "
                         "same session. A folder stands for every .sif inside it.")
                reg_found, reg_problems = _expand_paths(reg_text)
                for msg in reg_problems:
                    st.warning(msg)
                s["reg_sources"] = _path_sources(reg_found)
            ref_options = list(s["channels"]) or list(bc.MCL_CHANNELS)
            s["reference"] = st.selectbox(
                "Reference channel", ref_options, key="blink_reference",
                help="Particle positions are given in this channel's pixels; the other "
                     "channels are mapped onto it.")
            s["refine"] = st.checkbox(
                "Fine-shift each movie", value=True, key="blink_refine",
                help="Adds each movie's own small offset per channel on top of the "
                     "registration (the alignment drifts by about a pixel within a session).")
        else:
            s["channels"] = (bc.NIKON_CHANNEL,)
            s["reference"] = bc.NIKON_CHANNEL
            s["reg_sources"], s["refine"] = [], False
            st.subheader("Spectral calibration")
            s["cal_uploads"] = file_uploader_with_clear(
                "Calibration files (saving_info + fits), optional", key="blink_cal",
                type=["pkl"], accept_multiple_files=True,
                help="The same pair Get Spectra takes (saving_info_YYMMDD_no_tracking.pkl and "
                     "YYMMDD_fits.pkl), from the calibration nearest the session. Needed for "
                     "the spectra; without it only the image channel is analysed.") or []

        st.subheader("Finding particles")
        s["det_k"] = st.number_input(
            "Detection threshold (noise σ)", min_value=3.0, max_value=50.0, value=6.0, step=0.5,
            key="blink_det_k",
            help="A spot has to stand this many robust noise sigmas above its surroundings "
                 "in the projection image.")
        s["min_distance"] = st.number_input("Minimum distance (px)", min_value=2, max_value=20,
                                            value=4, key="blink_min_dist")
        s["use_peak"] = st.checkbox(
            "Also search the peak image", value=True, key="blink_use_peak",
            help="Besides the time average, look in an image of the brightest five-frame "
                 "average each pixel reaches. That finds particles that are ON too rarely "
                 "to show in the average. Detections that then show no signal are dropped.")

        st.subheader("Measuring intensity")
        s["r_ap"] = st.number_input(
            "Aperture radius (px)", min_value=1.5, max_value=6.0, value=3.0, step=0.5,
            key="blink_r_ap",
            help="Pixels within this radius are summed. Smaller apertures collect less of "
                 "the particle and, on this camera, give noise with a longer tail.")
        c1, c2 = st.columns(2)
        s["r_in"] = c1.number_input("Background from (px)", min_value=2.0, max_value=12.0,
                                    value=5.0, step=0.5, key="blink_r_in")
        s["r_out"] = c2.number_input("to (px)", min_value=4.0, max_value=16.0, value=8.0,
                                     step=0.5, key="blink_r_out",
                                     help="The local background of every frame is the mean of "
                                          "the ring between these radii, leaving out pixels "
                                          "next to other particles.")
        s["correct_ap"] = st.checkbox(
            "Correct for light outside the aperture", value=True, key="blink_correct_ap",
            help="Divides by the share of a particle's light that falls inside the aperture, "
                 "measured on the movie's own isolated particles (light within 6 px counted "
                 "as all of it), so brightness does not depend on the radius chosen.")

        st.subheader("ON and OFF")
        s["k"] = st.number_input(
            "Threshold (σ above the OFF level)", min_value=2.0, max_value=10.0, value=3.5,
            step=0.5, key="blink_k",
            help="A frame is ON when it is more than this many standard deviations of the "
                 "OFF level above its mean. The paper uses 3 to 4.")
        s["mode"] = st.selectbox(
            "OFF level", bc.OFF_MODES, key="blink_off_mode",
            help="- **Auto (paper rule)**: the trace's lowest level is the OFF state, also "
                 "when it sits above background (flickering). A particle that is above "
                 "background throughout and shows no second level is measured against the "
                 "background instead, so it comes out ON all the time.  \n"
                 "- **Lowest level of each trace**: always the lowest level.  \n"
                 "- **Background**: the background wherever the lowest level sits above it.")
        s["spikes"] = st.selectbox(
            "Single-frame ON events", bc.SPIKE_RULES, key="blink_spikes",
            help="Camera noise has a long high-side tail: by itself it puts about 1% of "
                 "frames above a 3.5 σ threshold, almost always one frame at a time.  \n"
                 "- **Keep only strong ones**: a lone ON frame counts if it clears twice the "
                 "threshold margin.  \n"
                 "- **Keep all**: every frame above the threshold is ON, as in the paper; "
                 "the duty cycle then carries the noise floor shown per channel.  \n"
                 "- **Drop all**: ON events last at least two frames.")

        st.subheader("Which particles count")
        s["drop_dark"] = st.checkbox(
            "Drop detections without signal", value=True, key="blink_drop_dark",
            help="A detection is kept when at least one channel shows ON events, steady "
                 "light, or a time-averaged brightness of half a noise σ or more.")
        s["min_nn"] = st.number_input(
            "Drop particles closer than (px)", min_value=0.0, max_value=30.0,
            value=float(2 * 3.0 + 1), step=1.0, key="blink_min_nn",
            help="Particles with a neighbour inside this distance share light with it. "
                 "0 keeps all.")
        s["center_pct"] = st.slider(
            "Field used (% of the half-width, from the centre)", 30, 100, 100, 5,
            key="blink_center",
            help="The paper restricts the analysis to the centre of the field, where the "
                 "excitation is even.")
        s["max_bright"] = st.number_input(
            "Drop particles brighter than (× median)", min_value=0.0, value=0.0, step=1.0,
            key="blink_max_bright",
            help="Time-averaged brightness in any channel relative to that channel's median "
                 "particle; clusters are several times brighter. 0 keeps all.")
        s["drop_steady"] = st.checkbox(
            "Drop particles that never blink", value=False, key="blink_drop_steady",
            help="Leaves out particles that are steady in every channel they emit in, which "
                 "are usually small clusters.")
    return s


# ---------------------------------------------------------------------------
# One movie
# ---------------------------------------------------------------------------
def _run_movie(src, s, calibration, cal_key):
    """Measure, analyse and filter one movie. Returns a result dict, or None."""
    mv = _movie(src.key, src.path)
    if mv.n_frames < MIN_MOVIE_FRAMES:
        st.warning(f"{src.label} has {mv.n_frames} frame(s); it is not a movie and was skipped.")
        return None
    det = (float(s["det_k"]), int(s["min_distance"]), bool(s["use_peak"]))
    ap = (float(s["r_ap"]), float(s["r_in"]), float(s["r_out"]))
    bar = st.progress(0.0, text=f"Reading {src.label}...")

    def progress(frac):
        bar.progress(float(min(max(frac, 0.0), 1.0)), text=f"Reading {src.label}...")

    try:
        if s["scope"] == MCL:
            if mv.shape[0] < 64 or mv.shape[1] < 64:
                st.error(f"{src.label}: unexpected frame size {mv.shape}.")
                return None
            reg_splits, reg_key = [], []
            full = bc.mcl_regions(mv.shape)
            for r in s["reg_sources"]:
                try:
                    frame = _first_frame_pps(r.key, r.path)
                except Exception as e:
                    st.warning(f"Could not read registration image {r.label}: {e}")
                    continue
                if frame.shape != mv.shape:
                    st.warning(f"Registration image {r.label} has another frame size; left out.")
                    continue
                reg_splits.append({ch: full[ch].crop(frame) for ch in s["channels"]})
                reg_key.append(r.key)
            m = _measure_mcl(src.key, src.path, s["channels"], s["reference"], tuple(reg_key),
                             reg_splits, s["refine"], det, ap, s["correct_ap"], progress)
            regions = {ch: reg for ch, reg in full.items() if ch in s["channels"]}
            frames, pix_um = mv.frames, MCL_PIX_UM
            mkey = (src.key, s["channels"], s["reference"], tuple(reg_key), s["refine"], det, ap,
                    s["correct_ap"])
        else:
            m = _measure_nikon(src.key, src.path, cal_key, calibration, det, ap,
                               s["correct_ap"], progress)
            r0, c0, h, w = m["region"]
            regions = {bc.NIKON_CHANNEL: bc.Region(bc.NIKON_CHANNEL, r0, c0, h, w)}
            frames, pix_um = mv.frames[:, ::-1, :], NIKON_PIX_UM
            mkey = (src.key, "nikon", cal_key, det, ap, s["correct_ap"])
    finally:
        bar.empty()

    channels = s["channels"]
    an = _analyze(mkey, m["traces"], m["blank"], channels, float(s["k"]), s["mode"], s["spikes"],
                  mv.cycle_s, mv.exposure_s)
    N = len(m["ref_xy"])
    summary = an["summary"]
    reasons = {}
    keep = np.ones(N, dtype=bool)

    def drop(mask, why):
        nonlocal keep
        n = int((mask & keep).sum())
        if n:
            reasons[why] = n
        keep &= ~mask

    if N:
        if s["drop_dark"]:
            drop(~bc.emitting(summary, an["noise"], N), "no signal")
        if s["min_nn"] > 0:
            drop(bc.nearest_neighbor(m["ref_xy"]) < s["min_nn"], "too close to a neighbour")
        if s["center_pct"] < 100:
            ref = regions[s["reference"]]
            half = min(ref.h, ref.w) / 2.0
            d = np.hypot(m["ref_xy"][:, 0] - ref.w / 2.0, m["ref_xy"][:, 1] - ref.h / 2.0)
            drop(d > half * s["center_pct"] / 100.0, "outside the centre of the field")
        piv_state = summary.pivot(index="particle", columns="channel", values="state")
        if s["drop_steady"]:
            st_arr = piv_state.reindex(range(N)).to_numpy()
            emits = st_arr != bc.STATE_DARK
            steady = (st_arr == bc.STATE_STEADY) | ~emits
            drop(steady.all(axis=1) & emits.any(axis=1), "never blinks")
        if s["max_bright"] > 0:
            piv = summary.pivot(index="particle", columns="channel", values="mean_pps") \
                .reindex(range(N))
            med = piv[keep].median(axis=0)
            too = (piv > s["max_bright"] * med.clip(lower=1e-9)).any(axis=1).to_numpy()
            drop(too, "too bright")
    return {"src": src, "movie": mv, "frames": frames, "regions": regions, "channels": channels,
            "m": m, "an": an, "keep": keep, "reasons": reasons, "pix_um": pix_um, "mkey": mkey}


def _tables(results):
    """Pooled per-particle and per-event tables of the kept particles."""
    summ, events = [], []
    for r in results:
        ids = np.flatnonzero(r["keep"])
        s = r["an"]["summary"]
        s = s[s["particle"].isin(ids)].copy()
        m = r["m"]
        s.insert(0, "file", r["src"].label)
        s["x_ref_px"] = m["ref_xy"][s["particle"], 0]
        s["y_ref_px"] = m["ref_xy"][s["particle"], 1]
        cidx = s["channel"].map({ch: i for i, ch in enumerate(r["channels"])}).to_numpy()
        s["x_channel_px"] = m["ch_xy"][s["particle"].to_numpy(), cidx, 0]
        s["y_channel_px"] = m["ch_xy"][s["particle"].to_numpy(), cidx, 1]
        s["detected_in_channel"] = m["detected"][s["particle"].to_numpy(), cidx]
        summ.append(s)
        e = r["an"]["events"]
        e = e[e["particle"].isin(ids)].copy()
        e.insert(0, "file", r["src"].label)
        events.append(e)
    return (pd.concat(summ, ignore_index=True) if summ else pd.DataFrame(),
            pd.concat(events, ignore_index=True) if events else pd.DataFrame())


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------
def _palette_controls(channels, key):
    palette = st.selectbox(
        "Colours", [p for p in mm.PALETTES if not p.startswith("Green / Magenta")], key=key,
        help="Each channel in the colour of its part of the spectrum (NIR, which has none, "
             "in pink). The default set stays distinguishable with red-green or blue-yellow "
             "colour blindness.")
    return mm.channel_colors(palette, list(channels))


def _field_image(r, s):
    """RGB (MCL) or grey (Nikon) picture of the field for the map."""
    proj = _projections(r["src"].key, r["src"].path)
    if s["scope"] == MCL:
        split = bc.split(proj["mean"], r["regions"])
        ref = r["regions"][s["reference"]]
        chans = {ch: mm.warp_to_reference(split[ch], r["m"]["mats"][ch], (ref.h, ref.w))
                 for ch in r["channels"]}
        colors = mm.channel_colors("Intuitive, colorblind-safe", list(r["channels"]))
        limits = {ch: mm.display_limits([img], 0.3) for ch, img in chans.items()}
        return (mm.composite(chans, colors, limits, gamma=0.7) * 255).astype(np.uint8), colors
    mean_f = proj["mean"][::-1]
    lo, hi = np.percentile(mean_f, [1, 99.7])
    g = np.clip((mean_f - lo) / max(hi - lo, 1e-9), 0, 1) ** 0.7
    return (np.repeat(g[..., None], 3, axis=2) * 255).astype(np.uint8), {}


def _section_field(r, s, kept_summary):
    m, mv = r["m"], r["movie"]
    N, keep = len(m["ref_xy"]), r["keep"]
    c = st.columns(5)
    c[0].metric("Frames", f"{mv.n_frames}")
    c[1].metric("Frame interval", f"{mv.cycle_s * 1000:.1f} ms")
    c[2].metric("Duration", f"{mv.n_frames * mv.cycle_s:.1f} s")
    c[3].metric("Detections", f"{N}")
    c[4].metric("Particles analysed", f"{int(keep.sum())}")
    if r["reasons"]:
        st.caption("Left out: " + "; ".join(f"{n} {why}" for why, n in r["reasons"].items())
                   + (f"; {m['n_detected'] - N} too near the edge of a channel"
                      if m["n_detected"] > N else "") + ".")
    if m["unregistered"]:
        st.warning(f"Could not register {', '.join(m['unregistered'])} onto {s['reference']}: "
                   "too few particles in common. Those channels are measured at unregistered "
                   "positions; add a registration image.")

    cs = bc.channel_summary(kept_summary, r["an"]["noise"], r["channels"])
    st.dataframe(pd.DataFrame({
        "Channel": cs["channel"],
        "Duty cycle (mean ± SD)": [f"{a:.3f} ± {b:.3f}" for a, b in
                                   zip(cs["duty cycle (mean)"], cs["duty cycle (SD)"].fillna(0))],
        "Duty cycle (median)": cs["duty cycle (median)"].map(lambda v: f"{v:.3f}"),
        "Brightness while ON (pps)": cs["PPS while ON (mean)"].map(lambda v: _fmt(v, 3)),
        "Time-averaged brightness (pps)": cs["time-avg brightness (pps)"].map(lambda v: _fmt(v, 3)),
        "Photons per ON event": cs["photons per event"].map(lambda v: _fmt(v, 3)),
        "ON events per particle": cs["events per particle"].map(lambda v: _fmt(v, 3)),
        "Particles emitting": [f"{a} of {b}" for a, b in zip(cs["not dark"], cs["particles"])],
        "Noise floor (duty cycle)": cs["false-ON rate (blank)"].map(lambda v: f"{v:.4f}"),
    }), hide_index=True, **_STRETCH)
    st.caption("Means over the particles analysed in this movie. *Particles emitting*: those "
               "with ON events or steady light in that channel. *Noise floor*: the duty cycle "
               "the same rule gives on empty spots of the field, from camera noise alone.")

    img, colors = _field_image(r, s)
    mcl = s["scope"] == MCL
    # MCL images are shown with row 0 at the bottom, as in the other MCL tools;
    # the Nikon frame is already flipped for display.
    fig = px.imshow(img, origin="lower" if mcl else "upper", binary_string=True)
    fig.update_traces(hoverinfo="skip", hovertemplate=None)
    H, W = img.shape[:2]
    if mcl:
        xs, ys = m["ref_xy"][:, 0], m["ref_xy"][:, 1]
    else:
        r0, c0, _h, _w = m["region"]
        xs, ys = m["ref_xy"][:, 0] + c0, m["ref_xy"][:, 1] + r0
    duty = r["an"]["summary"].pivot(index="particle", columns="channel", values="duty_cycle") \
        .reindex(range(N))
    hover = np.array([" · ".join(f"{ch} {duty.loc[i, ch]:.3f}" for ch in r["channels"])
                      if N else "" for i in range(N)], dtype=object)
    ids = np.arange(N)
    if (~keep).any():
        fig.add_trace(go.Scatter(
            x=xs[~keep], y=ys[~keep], mode="markers", name="left out",
            marker=dict(symbol="x-thin", size=7, line=dict(color="#9a9a9a", width=1)),
            customdata=ids[~keep], text=hover[~keep],
            hovertemplate="detection %{customdata} (left out)<br>duty cycle %{text}<extra></extra>"))
    fig.add_trace(go.Scatter(
        x=xs[keep], y=ys[keep], mode="markers", name="analysed",
        marker=dict(symbol="circle-open", size=13, color="white", line=dict(width=1.2)),
        customdata=ids[keep], text=hover[keep],
        hovertemplate="particle %{customdata}<br>duty cycle %{text}<extra></extra>"))
    fig.update_layout(height=640, margin=dict(l=0, r=0, t=6, b=0), showlegend=False,
                      paper_bgcolor="white", plot_bgcolor="black", dragmode="pan")
    fig.update_xaxes(visible=False, range=[-0.5, W - 0.5], constrain="domain")
    fig.update_yaxes(visible=False, scaleanchor="x", constrain="domain",
                     range=[-0.5, H - 0.5] if mcl else [H - 0.5, -0.5])
    left, right = st.columns([3, 2])
    with left:
        st.caption("Time-averaged image" + (
            ", channels registered and overlaid (" + ", ".join(r["channels"]) + ")" if mcl else "")
            + ". Circles are the particles analysed, crosses the detections left out. "
              "Click a circle to pick that particle.")
        event = _show(fig, key=f"blink_map_{r['src'].label}", on_select="rerun",
                      selection_mode="points")
        picked = _picked_particle(event)
        seen_key = "blink_map_seen"
        if picked is not None and st.session_state.get(seen_key) != (r["src"].label, picked):
            st.session_state[seen_key] = (r["src"].label, picked)
            if picked < N and keep[picked]:
                st.session_state[PID_KEY] = int(picked)
        pid = st.session_state.get(PID_KEY)
        if pid is not None and pid < N and keep[pid]:
            st.caption(f"Selected: particle {pid}. Open **One particle** for its traces and "
                       "video.")
    with right:
        st.markdown("**Measurement**")
        frac = ", ".join(f"{ch} {f:.2f}" for ch, f in zip(r["channels"], m["ap_fraction"]))
        st.caption(f"Share of a particle's light inside the {s['r_ap']:g} px aperture: {frac}"
                   + (" (corrected for)." if s["correct_ap"] else " (not corrected for)."))
        noise = r["an"]["noise"]
        st.caption("Noise of one frame's measurement on empty spots: " + ", ".join(
            f"{ch} {v:.0f} pps" for ch, v in zip(noise["channel"], noise["background_sigma_pps"])
            if np.isfinite(v)) + ".")
        if mcl and m["reg_table"]:
            st.markdown("**Channel registration**")
            reg = pd.DataFrame(m["reg_table"])
            st.dataframe(reg[["channel", "method", "matches", "rms (px)", "dx (px)", "dy (px)"]],
                         hide_index=True, **_STRETCH)
            st.caption("Onto the reference channel, from "
                       + ("the registration images" if s["reg_sources"] else "the movie's own "
                          "particles") + "; rms is the residual of the matched particles.")
            with st.expander("Full transforms"):
                st.dataframe(reg, hide_index=True, **_STRETCH)


def _picked_particle(event):
    try:
        pts = event["selection"]["points"] if isinstance(event, dict) else event.selection.points
    except (KeyError, AttributeError, TypeError):
        return None
    for p in pts or []:
        cd = p.get("customdata") if isinstance(p, dict) else None
        if cd is not None:
            return int(cd[0] if isinstance(cd, (list, tuple, np.ndarray)) else cd)
    return None


def _section_ensemble(results, summary, events, s, r_sel):
    channels = s["channels"]
    if summary.empty:
        st.info("No particles to summarise.")
        return
    n_part = summary.groupby("file")["particle"].nunique().sum()
    st.caption(f"{n_part} particles from {summary['file'].nunique()} movie(s).")

    st.markdown("**Duty cycle** (fraction of the movie spent ON)")
    zoom = st.radio("Range", ["0 to 1", "0 to 0.2"], horizontal=True, key="blink_duty_zoom",
                    label_visibility="collapsed")
    edges = np.linspace(0, 1, 41) if zoom == "0 to 1" else np.linspace(0, 0.2, 41)
    _show(_histograms(summary, "duty_cycle", channels, edges=edges, xlabel="Duty cycle"),
          key="blink_h_duty")

    st.markdown("**Per-channel means** (dots: particles; marker: mean ± SD)")
    _show(_strip_means(summary, [("duty_cycle", "Duty cycle"),
                                 ("on_pps", "Brightness while ON (pps)"),
                                 ("on_dwell_s", "ON dwell (s)"),
                                 ("off_dwell_s", "OFF dwell (s)")], channels),
          key="blink_strip")

    st.markdown("**Brightness**")
    quantities = {
        "Brightness while ON, per particle (pps)": (summary, "on_pps", "Particles"),
        "Time-averaged brightness, per particle (pps)": (summary, "mean_pps", "Particles"),
        "Photons collected over the movie, per particle": (summary, "total_photons", "Particles"),
        "Mean brightness of each ON event (pps)": (events, "mean_pps", "ON events"),
        "Photons in each ON event": (events, "photons", "ON events"),
        "Duration of each ON event (s)": (events, "duration_s", "ON events"),
    }
    q = st.selectbox("Quantity", list(quantities), key="blink_quantity")
    df, col, ylabel = quantities[q]
    if df.empty or not (df[col] > 0).any():
        st.info("Nothing to plot for this quantity.")
    else:
        _show(_histograms(df, col, channels, edges=_log_edges(df[col]), xlabel=q, log_x=True,
                          ylabel=ylabel, title_stat="median"), key="blink_h_bright")
        st.caption("Logarithmic bins. Brightness is above the local background; photons are "
                   "brightness × exposure summed over the frames.")

    if len(channels) > 1:
        st.markdown("**Between channels**")
        c1, c2, c3 = st.columns([2, 1, 1])
        qty = c1.selectbox("Compare", ["duty_cycle", "on_pps", "mean_pps", "n_events"],
                           format_func={"duty_cycle": "Duty cycle",
                                        "on_pps": "Brightness while ON (pps)",
                                        "mean_pps": "Time-averaged brightness (pps)",
                                        "n_events": "ON events"}.get, key="blink_cmp_qty")
        a = c2.selectbox("Across", channels, index=0, key="blink_cmp_a")
        b = c3.selectbox("Up", channels, index=min(2, len(channels) - 1), key="blink_cmp_b")
        piv = summary.pivot_table(index=["file", "particle"], columns="channel", values=qty)
        left, right = st.columns([3, 2])
        with left:
            if a in piv and b in piv:
                d = piv[[a, b]].dropna().reset_index()
                hi = float(np.nanmax(d[[a, b]].to_numpy())) if len(d) else 1.0
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=[0, hi], y=[0, hi], mode="lines",
                                         line=dict(color=AXIS, width=1), hoverinfo="skip"))
                fig.add_trace(go.Scatter(
                    x=d[a], y=d[b], mode="markers",
                    marker=dict(size=8, color=NEUTRAL, opacity=0.7,
                                line=dict(color="white", width=1)),
                    customdata=np.column_stack([d["particle"], d["file"]]),
                    hovertemplate=f"particle %{{customdata[0]}}<br>{a} %{{x:.3g}}<br>{b} %{{y:.3g}}"
                                  "<extra>%{customdata[1]}</extra>"))
                fig.update_xaxes(title_text=a, rangemode="tozero")
                fig.update_yaxes(title_text=b, rangemode="tozero")
                _show(_style(fig, height=380), key="blink_cmp_scatter")
                st.caption("One dot per particle; the line marks equal values in both channels.")
        with right:
            mat = _pooled_coincidence(results)
            fig = go.Figure(go.Heatmap(
                z=mat, x=list(channels), y=list(channels), zmin=0, zmax=1, xgap=2, ygap=2,
                colorscale=[[0, "#f1f6ff"], [1, "#0f4a96"]], showscale=False,
                hovertemplate="while %{y} is ON, %{x} is ON %{z:.2f} of the time"
                              "<extra></extra>"))
            fig.update_yaxes(autorange="reversed", title_text="While this channel is ON")
            fig.update_xaxes(title_text="fraction of those frames this one is ON too", side="top")
            fig = _style(fig, height=380)
            fig.update_yaxes(showgrid=False)
            for i, row in enumerate(mat):          # numbers in ink that reads on the cell
                for j, v in enumerate(row):
                    if np.isfinite(v):
                        fig.add_annotation(x=channels[j], y=channels[i], text=f"{v:.2f}",
                                           showarrow=False,
                                           font=dict(size=13, color="white" if v > 0.55 else INK))
            _show(fig, key="blink_coinc")
            st.caption("Frames pooled over all particles. Unequal off-diagonal pairs mean one "
                       "channel is ON more often than the other.")

    with st.expander(f"Through the movie ({r_sel['src'].label})"):
        ot = bc.over_time(r_sel["m"]["traces"][r_sel["keep"]], r_sel["an"]["on"][r_sel["keep"]])
        t = np.arange(r_sel["movie"].n_frames) * r_sel["movie"].cycle_s
        specs = [("fraction_on", "Fraction of particles ON"),
                 ("intensity", "Summed intensity (÷ its time mean)"),
                 ("cumulative_cycles", "ON events so far, per particle")]
        fig = make_subplots(rows=1, cols=3, subplot_titles=[t_ for _, t_ in specs],
                            horizontal_spacing=0.06)
        for j, (name, _t) in enumerate(specs, start=1):
            for c, ch in enumerate(channels):
                fig.add_trace(go.Scatter(
                    x=t, y=ot[name][c], mode="lines", name=ch, legendgroup=ch,
                    showlegend=(j == 1), line=dict(color=PLOT_COLORS.get(ch, NEUTRAL), width=1.4),
                    hovertemplate="%{x:.1f} s<br>%{y:.3g}<extra>" + ch + "</extra>"),
                    row=1, col=j)
            fig.update_xaxes(title_text="Time (s)", row=1, col=j)
            fig.update_yaxes(rangemode="tozero", row=1, col=j)
        _show(_style(fig, height=320, legend=len(channels) > 1), key="blink_over_time")
        st.caption("Flat curves and a steadily rising event count mean no photobleaching or "
                   "statistical aging over the movie (as in the paper's Fig. 2m-o).")


def _pooled_coincidence(results):
    C = len(results[0]["channels"])
    num, den = np.zeros((C, C)), np.zeros(C)
    for r in results:
        on = r["an"]["on"][r["keep"]]
        flat = on.transpose(1, 0, 2).reshape(C, -1)
        for a in range(C):
            den[a] += flat[a].sum()
            for b in range(C):
                num[a, b] += (flat[a] & flat[b]).sum()
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den[:, None] > 0, num / den[:, None], np.nan)


def _video_out(state_key, sig, name):
    """Show the video rendered under ``state_key`` if it matches ``sig``."""
    vid = st.session_state.get(state_key)
    if not vid:
        return
    if vid["sig"] != sig:
        st.caption("Settings changed since the last render; render again to update the video.")
        return
    st.video(vid["bytes"], format="video/mp4", loop=True)
    st.download_button(f"Download video ({len(vid['bytes']) / 1e6:.1f} MB)", vid["bytes"],
                       file_name=name, mime="video/mp4", key=state_key + "_dl")


def _render(state_key, sig, frames_fn, n_frames, fps, quality=7):
    bar = st.progress(0.0, text="Rendering video...")
    try:
        data = bv.encode_mp4(frames_fn(), fps, n_frames=n_frames, quality=quality,
                             progress=lambda f: bar.progress(f, text="Rendering video..."))
    finally:
        bar.empty()
    st.session_state[state_key] = {"sig": sig, "bytes": data}


def _frame_range(mv, key):
    T = mv.n_frames
    c1, c2, c3 = st.columns([3, 1, 1])
    f0, f1 = c1.slider("Frames", 1, T, (1, T), key=key + "_range")
    step = c2.number_input("Every n-th frame", min_value=1, max_value=20, value=1, key=key + "_step")
    real = 1.0 / mv.cycle_s / step
    fps = c3.number_input("Playback (frames/s)", min_value=1.0, max_value=60.0,
                          value=float(np.clip(round(real, 1), 1.0, 60.0)), step=1.0,
                          key=key + "_fps",
                          help=f"{real:.1f} plays in real time.")
    idx = list(range(f0 - 1, f1, int(step)))
    return idx, float(fps)


def _section_particle(r, s, calibration, fits, cal_key):
    mv, m, an = r["movie"], r["m"], r["an"]
    channels = r["channels"]
    ids = np.flatnonzero(r["keep"])
    if not len(ids):
        st.info("No particles to show for this movie.")
        return
    summ = an["summary"]
    c1, c2 = st.columns([2, 3])
    order_by = c1.selectbox("Order particles by",
                            ["Most ON events", "Highest duty cycle", "Brightest", "Number"],
                            key="blink_order")
    per = summ[summ["particle"].isin(ids)].groupby("particle").agg(
        events=("n_events", "sum"), duty=("duty_cycle", "max"), bright=("mean_pps", "sum"))
    if order_by == "Most ON events":
        ids = per.sort_values("events", ascending=False).index.to_numpy()
    elif order_by == "Highest duty cycle":
        ids = per.sort_values("duty", ascending=False).index.to_numpy()
    elif order_by == "Brightest":
        ids = per.sort_values("bright", ascending=False).index.to_numpy()
    ids = [int(i) for i in ids]
    # The choice is kept under PID_KEY, which is not a widget key: Streamlit
    # forgets a widget's own state whenever another section is shown.
    want = st.session_state.get(PID_KEY)
    st.session_state["blink_pid_widget"] = want if want in ids else ids[0]

    def _picked():          # runs before the rerun, so the line above sees the new choice
        st.session_state[PID_KEY] = st.session_state["blink_pid_widget"]

    pid = c2.selectbox(
        "Particle", ids, key="blink_pid_widget", on_change=_picked,
        format_func=lambda i: f"{i}   ({int(per.loc[i, 'events'])} events, "
                              f"max duty cycle {per.loc[i, 'duty']:.3f})")
    st.session_state[PID_KEY] = pid
    rows = [summ[(summ["particle"] == pid) & (summ["channel"] == ch)].iloc[0] for ch in channels]
    t = np.arange(mv.n_frames) * mv.cycle_s

    # Background trace: the blank aperture nearest the particle, per channel.
    background = None
    if m["blank"].shape[1]:
        background = [m["blank"][c, int(np.argmin(np.hypot(
            *(m["blank_xy"][c] - m["ch_xy"][pid, c]).T)))] for c in range(len(channels))]
    _show(_trace_figure(t, m["traces"][pid], an["on"][pid], rows, channels, background),
          key="blink_traces")
    st.caption("Coloured line: the particle, above its local background. Thin black line: an "
               "empty spot nearby, measured the same way. Shaded: ON. Horizontal line: the "
               "threshold.")

    table = pd.DataFrame([{
        "Channel": ch, "State": row["state"], "Duty cycle": round(row["duty_cycle"], 4),
        "ON events": int(row["n_events"]), "PPS while ON": _fmt(row["on_pps"], 4),
        "Time-avg pps": _fmt(row["mean_pps"], 4),
        "Photons (movie)": _fmt(row["total_photons"], 4),
        "Photons / event": _fmt(row["photons_per_event"], 4),
        "ON dwell (s)": _fmt(row["on_dwell_s"], 3), "OFF dwell (s)": _fmt(row["off_dwell_s"], 3),
        "OFF level (pps)": _fmt(row["off_level_pps"], 3), "OFF taken from": row["off_reference"],
    } for ch, row in zip(channels, rows)])
    st.dataframe(table, hide_index=True, **_STRETCH)
    with st.expander("ON events of this particle"):
        ev = an["events"][an["events"]["particle"] == pid]
        st.dataframe(ev.drop(columns=["particle"]).round(3), hide_index=True,
                     **_STRETCH)

    centers = bc.global_centers(m["ch_xy"], r["regions"], channels)[pid]
    stem = os.path.splitext(r["src"].label)[0]
    if s["scope"] == MCL:
        st.markdown("**Video of this particle, channels side by side**")
        c1, c2, c3, c4 = st.columns(4)
        half = c1.number_input("Half-width of the cut-out (px)", 4, 20, 7, key="blink_pv_half")
        scale = c2.number_input("Zoom (screen px per camera px)", 6, 30, 14, key="blink_pv_scale")
        merged = c3.checkbox("Add the overlay", value=True, key="blink_pv_merged")
        shared = c4.checkbox("Same brightness scale", value=False, key="blink_pv_shared",
                             help="Off: each channel is scaled to its own brightest frames, "
                                  "so dim channels stay visible. On: one scale for all, which "
                                  "shows their relative brightness.")
        colors = _palette_controls(channels, "blink_pv_palette")
        idx, fps = _frame_range(mv, "blink_pv")
        sig = (r["mkey"], pid, half, scale, merged, shared, tuple(colors.values()), tuple(idx),
               fps, s["k"], s["mode"], s["spikes"])
        if st.button("Render particle video", type="primary", key="blink_pv_go"):
            _render("blink_video_psf", sig, lambda: bv.psf_video(
                r["frames"], centers, channels, [colors[ch] for ch in channels],
                m["traces"][pid], an["on"][pid], [row["threshold_pps"] for row in rows],
                mv.cycle_s, half=int(half), scale=int(scale), idx=idx, share_scale=shared,
                merged=merged, title=f"Particle {pid}   {stem}", cps_factor=mv.cps_factor),
                len(idx), fps)
        _video_out("blink_video_psf", sig, f"{stem}_particle{pid}_channels.mp4")
        return

    # Nikon: the spectrum of this particle, frame by frame.
    st.markdown("**Spectrum of this particle**")
    if not calibration or not fits:
        st.info("Add the two calibration files in the sidebar to see spectra.")
        return
    r0, c0, _h, _w = m["region"]
    xy = (float(m["ref_xy"][pid, 0] + c0), float(m["ref_xy"][pid, 1] + r0))
    try:
        xs, ys, wl, spectra, _strip = _spectra(r["src"].key, r["src"].path, cal_key,
                                               calibration, fits, xy)
    except Exception as e:
        st.warning(f"No spectrum for this particle: {e}")
        return
    if xs - bc.SPEC_LEFT < 0:
        st.warning("Part of this particle's spectrum falls off the left edge of the detector; "
                   "the short-wavelength end is not real.")
    on = an["on"][pid, 0]
    c1, c2 = st.columns(2)
    rel_off = c1.checkbox(
        "Subtract the OFF-state spectrum", value=False, key="blink_spec_rel",
        help="Shows the change relative to this particle's mean spectrum over its OFF frames. "
             "Removes neighbours' spectra crossing the same rows in crowded fields.")
    if rel_off and (~on).any():
        spectra = spectra - spectra[~on].mean(axis=0)[None]
    left, right = st.columns(2)
    with left:
        fig = go.Figure()
        if (~on).any():
            fig.add_trace(go.Scatter(x=wl, y=spectra[~on].mean(axis=0), mode="lines",
                                     name=f"OFF ({int((~on).sum())} frames)",
                                     line=dict(color=NEUTRAL, width=2)))
        if on.any():
            fig.add_trace(go.Scatter(x=wl, y=spectra[on].mean(axis=0), mode="lines",
                                     name=f"ON ({int(on.sum())} frames)",
                                     line=dict(color="#e31705", width=2)))
        f_show = c2.slider("Show frame", 1, mv.n_frames, 1, key="blink_spec_frame")
        fig.add_trace(go.Scatter(x=wl, y=spectra[f_show - 1], mode="lines",
                                 name=f"frame {f_show} ({'ON' if on[f_show - 1] else 'off'})",
                                 line=dict(color="#191919", width=1)))
        fig.update_xaxes(title_text="Wavelength (nm)")
        fig.update_yaxes(title_text="Intensity (pps per pixel, 5-row mean)")
        _show(_style(fig, height=360, legend=True), key="blink_spec_mean")
    with right:
        order = np.argsort(wl)
        hi = float(np.percentile(spectra, 99.8))
        fig = go.Figure(go.Heatmap(
            x=t, y=wl[order], z=spectra[:, order].T, zmin=0, zmax=hi if hi > 0 else None,
            colorscale=[[0, "#ffffff"], [1, "#0f4a96"]],
            colorbar=dict(title="pps/px", thickness=12),
            hovertemplate="%{x:.2f} s<br>%{y:.0f} nm<br>%{z:.0f}<extra></extra>"))
        fig.update_xaxes(title_text="Time (s)")
        fig.update_yaxes(title_text="Wavelength (nm)")
        fig = _style(fig, height=360)
        fig.update_yaxes(showgrid=False)
        _show(fig, key="blink_spec_kymo")
    st.caption("Each spectrum is the mean of five detector rows through the particle's "
               "dispersed image, minus the local background, on the calibration's wavelength "
               "axis. Right: every frame's spectrum against time.")

    st.markdown("**Video: the particle and its spectrum, frame by frame**")
    c1, c2, c3 = st.columns(3)
    half = c1.number_input("Half-width of the cut-out (px)", 4, 20, 7, key="blink_sv_half")
    scale = c2.number_input("Zoom (screen px per camera px)", 6, 30, 16, key="blink_sv_scale")
    avg = c3.number_input("Average the spectrum over (frames)", 1, 20, 1, key="blink_sv_avg",
                          help="Running average of the spectrum line, to steady a noisy one.")
    idx, fps = _frame_range(mv, "blink_sv")
    sig = (r["mkey"], pid, half, scale, avg, rel_off, tuple(idx), fps, s["k"], s["mode"],
           s["spikes"])
    if st.button("Render spectrum video", type="primary", key="blink_sv_go"):
        _render("blink_video_spec", sig, lambda: bv.spectrum_video(
            r["frames"], (int(centers[0][0]), int(centers[0][1])), xs, ys, wl, spectra,
            m["traces"][pid, 0], on, rows[0]["threshold_pps"], mv.cycle_s, half=int(half),
            scale=int(scale), idx=idx, avg=int(avg), title=f"Particle {pid}   {stem}",
            cps_factor=mv.cps_factor), len(idx), fps)
    _video_out("blink_video_spec", sig, f"{stem}_particle{pid}_spectrum.mp4")


def _section_field_video(r, s):
    mv, m = r["movie"], r["m"]
    if s["scope"] != MCL:
        st.info("The merged-channel video is for MCL movies. For the Nikon, use the spectrum "
                "video under **One particle**.")
        return
    ref = r["regions"][s["reference"]]
    c1, c2 = st.columns([2, 3])
    picked = c1.multiselect("Channels to overlay", r["channels"], default=list(r["channels"]),
                            key="blink_fv_ch")
    chans = tuple(ch for ch in r["channels"] if ch in picked)
    if not chans:
        st.info("Pick at least one channel.")
        return
    with c2:
        colors = _palette_controls(chans, "blink_fv_palette")
    pid = st.session_state.get(PID_KEY)
    has_pid = pid is not None and pid < len(m["ref_xy"]) and bool(r["keep"][pid])
    region = st.radio("Region", ["Whole field", "Around the selected particle", "Box"],
                      horizontal=True, key="blink_fv_region")
    roi, marker = None, None
    if region == "Around the selected particle":
        if not has_pid:
            st.info("Pick a particle under **One particle** first.")
            return
        hw = st.slider("Half-width (px)", 10, 100, 30, key="blink_fv_hw")
        x, y = m["ref_xy"][pid]
        roi = (int(max(y - hw, 0)), int(min(y + hw + 1, ref.h)),
               int(max(x - hw, 0)), int(min(x + hw + 1, ref.w)))
        st.caption(f"Particle {pid} at ({x:.0f}, {y:.0f}) px of the {s['reference']} channel.")
    elif region == "Box":
        b = st.columns(4)
        col0 = b[0].number_input("Left (px)", 0, ref.w - 8, 0, key="blink_fv_c0")
        col1 = b[1].number_input("Right (px)", 8, ref.w, ref.w, key="blink_fv_c1")
        row0 = b[2].number_input("Bottom (px)", 0, ref.h - 8, 0, key="blink_fv_r0")
        row1 = b[3].number_input("Top (px)", 8, ref.h, ref.h, key="blink_fv_r1")
        if col1 - col0 < 8 or row1 - row0 < 8:
            st.warning("The box needs to be at least 8 px on a side.")
            return
        roi = (int(row0), int(row1), int(col0), int(col1))
        st.caption(f"In pixels of the {s['reference']} channel, as on the field map "
                   "(x to the right, y up).")
    if has_pid and region != "Around the selected particle":
        if st.checkbox(f"Circle particle {pid}", value=False, key="blink_fv_mark"):
            marker = tuple(m["ref_xy"][pid])
    elif region == "Around the selected particle":
        marker = None

    side = max((roi[1] - roi[0], roi[3] - roi[2])) if roi else max(ref.h, ref.w)
    c1, c2, c3, c4 = st.columns(4)
    scale = c1.number_input("Zoom (screen px per camera px)", 1, 16,
                            int(np.clip(round(640 / side), 1, 12)), key=f"blink_fv_scale_{region}")
    avg = c2.number_input("Average over (frames)", 1, 20, 1, key="blink_fv_avg",
                          help="Running average, to calm the noise. Blurs events shorter than "
                               "the window.")
    gamma = c3.slider("Gamma", 0.3, 1.5, 1.0, 0.05, key="blink_fv_gamma",
                      help="Below 1 lifts dim particles relative to bright ones.")
    bar_um = c4.number_input("Scale bar (µm, 0 = none)", min_value=0.0, value=5.0 if side > 120
                             else 1.0, step=1.0, key=f"blink_fv_bar_{region}")
    with st.expander("Brightness range per channel"):
        st.caption("In photons/s per pixel above each frame's baseline. Black at or below the "
                   "first value, full colour at or above the second.")
        auto = bv.merged_limits(r["frames"], r["regions"], chans, avg=int(avg))
        limits = {}
        for col, ch in zip(st.columns(len(chans)), chans):
            lo_a, hi_a = (v * mv.cps_factor for v in auto[ch])
            lo = col.number_input(f"{ch} black", min_value=0.0, value=float(f"{lo_a:.3g}"),
                                  format="%.4g", key=f"blink_fv_lo_{ch}_{avg}")
            hi = col.number_input(f"{ch} full", min_value=0.0, value=float(f"{hi_a:.3g}"),
                                  format="%.4g", key=f"blink_fv_hi_{ch}_{avg}")
            if hi <= lo:
                hi = lo + max(lo, 1.0)
            limits[ch] = (lo / mv.cps_factor, hi / mv.cps_factor)
    idx, fps = _frame_range(mv, "blink_fv")
    h_px = ((roi[1] - roi[0]) if roi else ref.h) * scale
    w_px = ((roi[3] - roi[2]) if roi else ref.w) * scale
    st.caption(f"{len(idx)} frames at {w_px} × {h_px} px. A full field of camera noise "
               "compresses poorly: expect a few tens of MB for 600 frames of the whole field.")
    sig = (r["mkey"], chans, tuple(colors.values()), roi, marker, scale, avg, gamma, bar_um,
           tuple(limits.values()), tuple(idx), fps)
    if st.button("Render field video", type="primary", key="blink_fv_go"):
        _render("blink_video_field", sig, lambda: bv.merged_video(
            r["frames"], r["regions"], chans, m["mats"], (ref.h, ref.w), colors, limits,
            mv.cycle_s, roi=roi, scale=int(scale), idx=idx, avg=int(avg), gamma=float(gamma),
            pix_um=r["pix_um"], scalebar_um=float(bar_um) or None, marker=marker),
            len(idx), fps, quality=6)
    stem = os.path.splitext(r["src"].label)[0]
    _video_out("blink_video_field", sig, f"{stem}_merged.mp4")


def _settings(s, results):
    out = {
        "tool": "PsyFit Blinking", "date": date.today().isoformat(),
        "method": "Mandal, Toll, Ma et al., Nat. Nanotechnol. 21, 1297 (2026), Blinking analysis",
        "microscope": s["scope"], "channels": list(s["channels"]), "reference": s["reference"],
        "detection": {"threshold_sigma": s["det_k"], "min_distance_px": s["min_distance"],
                      "peak_image": s["use_peak"]},
        "photometry": {"aperture_radius_px": s["r_ap"], "background_ring_px": [s["r_in"], s["r_out"]],
                       "aperture_corrected": s["correct_ap"]},
        "on_off": {"threshold_sigma": s["k"], "off_level": s["mode"],
                   "single_frame_events": s["spikes"],
                   "strong_spike_factor": bc.STRONG_SPIKE_FACTOR},
        "particle_filters": {"drop_without_signal": s["drop_dark"],
                             "min_neighbour_distance_px": s["min_nn"],
                             "field_used_pct": s["center_pct"],
                             "max_brightness_x_median": s["max_bright"],
                             "drop_never_blinking": s["drop_steady"]},
        "units": {"brightness": "photons/s (counts * 5 / gain / exposure), above local background",
                  "photons": "brightness * exposure, summed over frames"},
        "movies": [],
    }
    for r in results:
        mv, m = r["movie"], r["m"]
        out["movies"].append({
            "file": r["src"].label, "frames": mv.n_frames, "exposure_s": mv.exposure_s,
            "cycle_s": mv.cycle_s, "gain": mv.gain, "detections": int(len(m["ref_xy"])),
            "particles_analysed": int(r["keep"].sum()), "left_out": r["reasons"],
            "aperture_fraction": dict(zip(r["channels"], np.round(m["ap_fraction"], 4).tolist())),
            "noise": r["an"]["noise"].to_dict("records"),
            "registration": m["reg_table"],
            "matrices": {ch: np.asarray(mat).tolist() for ch, mat in m["mats"].items()},
        })
    return out


@st.cache_data(max_entries=4, show_spinner=False)
def _zip_bytes(sig, _results, _summary, _events, _settings_json):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("particles.csv", _summary.to_csv(index=False))
        z.writestr("on_events.csv", _events.to_csv(index=False))
        z.writestr("settings.json", _settings_json)
        for r in _results:
            ids = np.flatnonzero(r["keep"])
            if not len(ids):
                continue
            mv = r["movie"]
            cols = {"frame": np.arange(1, mv.n_frames + 1),
                    "time_s": np.arange(mv.n_frames) * mv.cycle_s}
            on_cols = dict(cols)
            for i in ids:
                for c, ch in enumerate(r["channels"]):
                    cols[f"p{i}_{ch}"] = np.round(r["m"]["traces"][i, c], 2)
                    on_cols[f"p{i}_{ch}"] = r["an"]["on"][i, c].astype(np.uint8)
            stem = os.path.splitext(r["src"].label)[0]
            z.writestr(f"traces/{stem}_traces_pps.csv", pd.DataFrame(cols).to_csv(index=False))
            z.writestr(f"traces/{stem}_on.csv", pd.DataFrame(on_cols).to_csv(index=False))
    return buf.getvalue()


def _section_downloads(results, summary, events, s):
    if summary.empty:
        st.info("Nothing to download yet.")
        return
    today = date.today().strftime("%Y%m%d")
    stems = [os.path.splitext(r["src"].label)[0] for r in results]
    base = stems[0] if len(stems) == 1 else f"{stems[0]}_and_{len(stems) - 1}_more"
    per_channel = []
    for r in results:
        ks = summary[summary["file"] == r["src"].label]
        cs = bc.channel_summary(ks, r["an"]["noise"], r["channels"])
        cs.insert(0, "file", r["src"].label)
        per_channel.append(cs)
    per_channel = pd.concat(per_channel, ignore_index=True)
    st.markdown("**Per channel and movie**")
    st.dataframe(per_channel.round(4), hide_index=True, **_STRETCH)
    c1, c2, c3, c4 = st.columns(4)
    c1.download_button("Per-channel summary (CSV)", per_channel.to_csv(index=False).encode(),
                       file_name=f"{base}_blinking_channels_{today}.csv", mime="text/csv")
    c2.download_button("Particles (CSV)", summary.to_csv(index=False).encode(),
                       file_name=f"{base}_blinking_particles_{today}.csv", mime="text/csv",
                       help="One row per particle and channel: duty cycle, brightness, dwell "
                            "times, OFF level and threshold, position.")
    c3.download_button("ON events (CSV)", events.to_csv(index=False).encode(),
                       file_name=f"{base}_blinking_events_{today}.csv", mime="text/csv",
                       help="One row per ON event: start, duration, mean and peak brightness, "
                            "photons.")
    settings_json = json.dumps(_settings(s, results), indent=2, default=float)
    if c4.checkbox("Prepare everything (ZIP)", key="blink_zip_prepare",
                   help="The three tables, the settings and registration, and every "
                        "particle's trace and ON/OFF calls frame by frame."):
        sig = tuple((r["mkey"], int(r["keep"].sum())) for r in results) + (
            s["k"], s["mode"], s["spikes"], settings_json)
        data = _zip_bytes(sig, results, summary, events, settings_json)
        c4.download_button(f"Download ZIP ({len(data) / 1e6:.1f} MB)", data,
                           file_name=f"{base}_blinking_{today}.zip", mime="application/zip")
    st.caption("Brightness is in photons per second above the local background; "
               "`on_pps` is the paper's PPS (mean while ON), `mean_pps` the average over the "
               "whole movie, `total_photons` that brightness × exposure summed over all frames.")


_METHOD = """
**What is measured.** Particles are found on the time-averaged image (and on an image of
each pixel's brightest five-frame average, for particles that are rarely ON). Each one's
intensity in a frame is the sum over a small aperture minus the local background of that
frame, in photons per second, measured separately in every channel at the registered
position.

**ON and OFF**, as in the paper's *Blinking analysis*: the OFF state of a trace is its
lowest intensity level, and a frame is ON when it lies more than *k* standard deviations
of that level above its mean (*k* = 3 to 4). For pure blinking the lowest level is the
background; where a particle flickers without going dark, its lowest level is still the
OFF state. A particle that stays above background and shows no second level is ON
throughout (duty cycle 1).

**Reported.** Duty cycle = fraction of the movie spent ON. Brightness while ON (the
paper's PPS) = mean photons per second over the ON frames. Time-averaged brightness and
total photons cover the whole movie. Every ON event is listed with its duration, mean and
peak brightness and photons. Each channel has its own trace, threshold and ON/OFF calls,
so channels of one particle can differ.

**One departure from the paper, on by default.** This camera's noise has a long high-side
tail: on empty spots it puts about 1% of frames above a 3.5 σ threshold, one frame at a
time, which would add a duty cycle of 1% and thousands of spurious events. A single-frame
ON event is therefore kept only if it clears twice the threshold margin; set *Single-frame
ON events* to *Keep all* for the frame-by-frame rule. The noise floor shown per channel is
what the chosen rule gives on empty spots.
"""


def _on_cloud():
    if os.environ.get("PSYFIT_ALLOW_BLINKING"):
        return False
    return os.path.isdir("/mount/src") or os.environ.get("HOSTNAME", "").startswith("streamlit")


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
def run():
    if _on_cloud():
        st.error("**Blinking is disabled on the cloud deployment.** A movie is several "
                 "hundred MB, more than the shared instance can hold. Use the lab's PsyFit "
                 "server or run PsyFit locally.")
        return
    _purge_tmp()
    s = _sidebar()
    with st.expander("How blinking is measured here"):
        st.markdown(_METHOD)
    if not s["sources"]:
        st.info("Add one or more `.sif` movies in the sidebar to begin."
                + (" For the MCL, also add single frames of a standard that emits in every "
                   "channel to register the channels on (optional)." if s["scope"] == MCL else ""))
        return
    if not s["channels"]:
        st.info("Pick at least one channel to analyse.")
        return
    if s["r_in"] <= s["r_ap"] or s["r_out"] <= s["r_in"] + 0.5:
        st.error("The background ring has to start outside the aperture and be at least "
                 "1 px wide.")
        return

    calibration = fits = None
    cal_key = ()
    if s["scope"] == NIKON and s["cal_uploads"]:
        from tools import get_spectra as gs
        cal_file, fit_file, err = gs._classify_calibration_uploads(s["cal_uploads"])
        if err:
            st.warning(err)
        elif cal_file is not None and fit_file is not None:
            try:
                calibration, fits = gs.read_in_calibration([cal_file, fit_file])
                cal_key = ((cal_file.name, cal_file.size), (fit_file.name, fit_file.size))
            except Exception as e:
                st.error(f"Could not read the calibration: {e}")
        else:
            st.info("Spectra need both calibration files: a 'saving_info' and a 'fits' .pkl.")

    results = []
    for src in s["sources"]:
        try:
            res = _run_movie(src, s, calibration, cal_key)
        except Exception as e:
            st.error(f"Could not analyse {src.label}: {type(e).__name__}: {e}")
            continue
        if res is not None:
            results.append(res)
    if not results:
        return
    if all(len(r["m"]["ref_xy"]) == 0 for r in results):
        st.warning("No particles found. Lower the detection threshold in the sidebar.")
        return

    summary, events = _tables(results)
    labels = [r["src"].label for r in results]
    top = st.columns([3, 2])
    section = top[0].radio("Show", SECTIONS, horizontal=True, key="blink_section",
                           label_visibility="collapsed")
    if len(results) > 1:
        chosen = top[1].selectbox("Movie", labels, key="blink_movie")
    else:
        chosen = labels[0]
        top[1].caption(chosen)
    r_sel = results[labels.index(chosen)]
    kept_summary = summary[summary["file"] == chosen] if not summary.empty else summary
    st.divider()

    if section == "Field":
        _section_field(r_sel, s, kept_summary)
    elif section == "All particles":
        _section_ensemble(results, summary, events, s, r_sel)
    elif section == "One particle":
        _section_particle(r_sel, s, calibration, fits, cal_key)
    elif section == "Field video":
        _section_field_video(r_sel, s)
    else:
        _section_downloads(results, summary, events, s)
