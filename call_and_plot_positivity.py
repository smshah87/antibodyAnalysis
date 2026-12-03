"""
Per-channel positivity calling + visual QC overlay.

Takes a per-cell CSV (from either the QuPath export script or cell_analysis.py)
and its source image, calls positive/negative/ambiguous cells in one or more
channels using a 2-component Gaussian Mixture Model on log intensity, and saves
an overlay image per channel so you can visually check whether the calls line
up with what's actually bright in the image.

If you pass --autofluor_channel, two things happen before thresholding:
  1. Spectral correction: a linear fit of each target channel against the
     autofluorescence channel (across all cells) estimates how much of that
     channel's signal tracks autofluorescence bleed-through, and subtracts it
     out. The fitted correlation (r) is printed -- if it's weak (this is
     common; autofluorescence bleed is often localized to a subset of
     punctate granules rather than a smooth whole-cell relationship), the
     correction will do very little, and that's reported rather than hidden.
  2. Granule burden flag: cells with unusually spiky/punctate autofluorescence
     signal (high Std.Dev./Median ratio in that channel) are flagged in a
     'high_granule_burden' column for manual review -- these are the cells
     most likely to have granule contamination that a smooth linear
     correction can't fully remove. Using --stat Median instead of Mean is
     the more effective fix for that specific problem (median is robust to
     the punctate spikes; see conversation history for why).

If you DON'T pass --autofluor_channel (no dedicated channel available), the
granule burden flag still runs, using a different signal: cell_analysis.py's
min_nucleus_area_um2 filter already finds small bright DAPI-channel objects
that are almost certainly debris rather than real nuclei, and reports how
much of each cell's footprint they cover (the 'Granule_Area' CSV column).
That gets reused here the same way -- no spectral correction in this case
(there's no channel to correct against), just the burden flag.

--compartment and --stat each accept either one value (applied to every
channel) or one value per --channels entry, matched positionally -- e.g.
--channels 1 2 --compartment Nucleus Cell --stat Mean Dot_Density calls
channel 1 on its nuclear Mean intensity and channel 2 on its whole-cell
Dot_Density (see cell_analysis.py's --puncta_channel). Dot_Count/Dot_Density
are only computed for the Cell compartment (puncta aren't confined to either
sub-region, so whole-cell is the only compartment that makes sense to count/
normalize them by) -- pass --compartment Cell for any channel using one of
those stats. --channels itself accepts any number of channels, and defaults
to every channel in the image except --dapi_channel and --autofluor_channel
(the usual case: every marker channel gets called).

Pixel size (microns/pixel) is never a user-supplied argument -- it's read back
automatically from --image via preprocess.get_pixel_size_um().

Usage:
    python call_and_plot_positivity.py \
        --csv cells.csv \
        --image image.tif \
        --compartment Nucleus Cytoplasm \
        --autofluor_channel 3 \
        --output_dir qc/

Output per channel:
    - <output_dir>/<name>_ch<N>_overlay.png   (image + positive/negative/ambiguous markers)
    - <output_dir>/<name>_ch<N>_histogram.png (intensity histogram with threshold)
    - <output_dir>/<name>_calls.csv           (original CSV + a call/probability column per channel,
                                                 a granule_burden/high_granule_burden flag, and
                                                 AF-corrected columns if --autofluor_channel was given)
"""

import argparse
import concurrent.futures
import os

import numpy as np
import pandas as pd
import tifffile
import matplotlib
matplotlib.use("Agg")  # file output only; the default Qt backend never frees closed figures without an event loop (~0.3 GB leaked per image)
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

import preprocess
import cell_analysis
from sklearn.mixture import GaussianMixture

CALL_COLORS = {"positive": (0.2, 1.0, 0.2), "negative": (1.0, 0.2, 0.2), "ambiguous": (1.0, 1.0, 0.2)}

# Separation below which a NON-punctate channel's split is flagged as low-confidence.
# Punctate channels (DEFAULT_DOT_FALLBACK_CHANNELS) are always called on
# Cell: Dot_Density instead -- see resolve_compartment_stat_with_dot_density_fallback().
DOT_DENSITY_FALLBACK_THRESHOLD = 1.2

# Channels allowed to use that fallback: only genuinely punctate markers. Under this
# project's channel convention (ch1 lineage marker, ch2 H4AC, ch3 DLL3, ch4 DAPI) that's
# DLL3 alone -- Olig2/Sox9 are diffuse nuclear stains, where dot counting mostly
# measures background speckle (checked on 1836: dot calls swung 99% -> 3% positive
# between adjacent fields of the same tissue). A weakly separated non-punctate
# channel keeps its intensity-based split instead.
DEFAULT_DOT_FALLBACK_CHANNELS = (3,)


def call_channel_positivity(df, channel, compartment="Cytoplasm", stat="Mean",
                             pos_thresh=0.8, neg_thresh=0.2, column_override=None, gmm=None):
    """
    Fits a 2-component GMM on log(intensity) for one channel/compartment and
    returns (probability_positive, call) where call is one of
    'positive' / 'negative' / 'ambiguous' based on pos_thresh/neg_thresh.

    column_override: if given, threshold on this column instead of the default
    "{compartment}: Channel {channel}: {stat}" -- used to threshold on the
    autofluorescence-corrected column when --autofluor_channel is supplied.

    gmm: a pre-fitted sklearn GaussianMixture to use instead of fitting a new
    one on just this df -- see fit_pooled_gmms(). Pass this when df is a
    single position's cells but you want to apply a threshold learned from
    cells pooled across many positions (a single position's own cells often
    aren't enough to reveal a real bimodal split for a sparse marker; fitting
    independently per position in that case just carves an arbitrary split
    out of what's really a unimodal population -- see run_full_pipeline.py).

    A cell whose entire compartment (e.g. Nucleus) was excluded by granule
    masking (see segment_granule_blobs()) has 0 pixels to average over there,
    so scipy's ndimage.mean/median/etc for it is NaN (0/0), not 0 -- this
    shows up as scipy's own "invalid value encountered in divide" warning at
    segmentation time, not here. Those cells are excluded from GMM fitting
    (a NaN would otherwise crash sklearn outright) and always reported as
    'ambiguous' with NaN probability, since there's no signal to call them
    on either way.
    """
    col = column_override or f"{compartment}: Channel {channel}: {stat}"
    if col not in df.columns:
        raise KeyError(f"Column '{col}' not found in CSV. Available columns include: "
                        f"{[c for c in df.columns if f'Channel {channel}' in c]}")

    x_raw = df[col].values.astype(float)
    valid = ~np.isnan(x_raw)
    if (~valid).any():
        print(f"  Note: {(~valid).sum()}/{len(df)} cell(s) have NaN in '{col}' (compartment fully "
              f"excluded by granule masking) -- excluded from GMM fitting, called 'ambiguous'")

    x = np.log1p(x_raw[valid]).reshape(-1, 1)
    proba_pos = np.full(len(df), np.nan)
    call = np.full(len(df), "ambiguous", dtype=object)

    if x.shape[0] == 0:
        # Every cell in this image has this compartment fully excluded by
        # granule masking -- no signal to fit or predict on at all, so the
        # whole image is 'ambiguous' (same outcome as the partial-NaN case
        # above, just for 100% of cells instead of some).
        print(f"  Note: all {len(df)} cell(s) have NaN in '{col}' (compartment fully "
              f"excluded by granule masking) -- no cells left to call, all 'ambiguous'")
        stats = {"separation": float("nan"), "threshold_raw": float("nan"), "column_used": col}
        return proba_pos, call, stats

    if gmm is None:
        gmm = GaussianMixture(n_components=2, random_state=0, n_init=10).fit(x)
    order = np.argsort(gmm.means_.flatten())
    neg_idx, pos_idx = order[0], order[1]

    proba_pos[valid] = gmm.predict_proba(x)[:, pos_idx]

    m_neg, m_pos = gmm.means_[neg_idx, 0], gmm.means_[pos_idx, 0]
    s_neg, s_pos = np.sqrt(gmm.covariances_[neg_idx, 0, 0]), np.sqrt(gmm.covariances_[pos_idx, 0, 0])
    separation = abs(m_pos - m_neg) / (0.5 * (s_neg + s_pos))
    threshold_raw = float(np.expm1(0.5 * (m_neg + m_pos)))

    call[valid] = np.select(
        [proba_pos[valid] > pos_thresh, proba_pos[valid] < neg_thresh],
        ["positive", "negative"],
        default="ambiguous",
    )

    stats = {"separation": separation, "threshold_raw": threshold_raw, "column_used": col}
    return proba_pos, call, stats


def _fit_2comp_gmm(x_raw):
    """
    Fits a 2-component GMM on log1p(x_raw) (dropping NaNs -- see
    call_channel_positivity's own docstring for why those occur). Returns
    (gmm, separation); (None, nan) if there are no valid cells at all.

    Separation formula matches call_channel_positivity() exactly (between-
    component mean distance / average component std, in log-intensity units).
    """
    x_raw = np.asarray(x_raw, dtype=float)
    valid = ~np.isnan(x_raw)
    x = np.log1p(x_raw[valid]).reshape(-1, 1)
    if x.shape[0] == 0:
        return None, float("nan")
    gmm = GaussianMixture(n_components=2, random_state=0, n_init=10).fit(x)
    order = np.argsort(gmm.means_.flatten())
    neg_idx, pos_idx = order[0], order[1]
    m_neg, m_pos = gmm.means_[neg_idx, 0], gmm.means_[pos_idx, 0]
    s_neg, s_pos = np.sqrt(gmm.covariances_[neg_idx, 0, 0]), np.sqrt(gmm.covariances_[pos_idx, 0, 0])
    separation = abs(m_pos - m_neg) / (0.5 * (s_neg + s_pos))
    return gmm, separation


def resolve_compartment_stat_with_dot_density_fallback(df, channel, compartment, stat,
                                                         on_demand_dot_density_fn=None,
                                                         fallback_channels=DEFAULT_DOT_FALLBACK_CHANNELS):
    """
    Fits a quick 2-component GMM on the requested (compartment, stat) column.
    A channel in fallback_channels (punctate markers, i.e. DLL3) is always
    called on 'Cell: Channel {channel}: Dot_Density' instead (the requested
    split's separation is printed for reference); it keeps the requested split
    only if Dot_Density can't be obtained. Any other channel keeps its own
    split, with a low-confidence warning if it separates below
    DOT_DENSITY_FALLBACK_THRESHOLD.

    on_demand_dot_density_fn: optional callable(channel) -> (dot_count_array,
    dot_density_array), each matching len(df), or None if it couldn't
    compute one (e.g. missing image/label-mask files). Called ONLY for a
    fallback channel whose 'Cell: Channel {channel}: Dot_Density' isn't
    already fully cached in df -- lets a caller compute it on the fly from the
    already-segmented image (no re-segmentation needed, see
    cell_analysis.compute_dot_density_for_image()) instead of just warning
    that the column is missing. The returned arrays are added to df in
    place. None (default) keeps the old warn-and-keep behavior when the
    column is absent.

    Caution this is an automatic, blanket version of a check the README
    originally documented as a manual, per-dataset judgment call for DLL3
    specifically -- a genuinely punctate marker, where mean intensity gets
    diluted by background between puncta. Applying it to ANY weakly-separated
    channel regardless of marker type is a real risk for a diffuse marker
    (e.g. a nuclear TF like Olig2/SOX9): puncta detection on non-punctate
    signal is mostly measuring noise, so a fallback "succeeding" there (i.e.
    producing separation >= 1) doesn't mean the resulting calls are more
    correct, just that the noise happened to split into two components.
    Always check the printed before/after separation and the resulting
    overlay before trusting a fallback result on a non-punctate channel.

    fallback_channels: only these channels may fall back (default
    DEFAULT_DOT_FALLBACK_CHANNELS, i.e. DLL3); None allows every channel. Any
    other weakly separated channel keeps its own (compartment, stat) split,
    with a warning.

    Returns (final_compartment, final_stat, gmm, separation, fell_back).
    gmm is already fitted on whichever column was ultimately chosen -- pass
    it straight to call_channel_positivity's gmm= to avoid refitting.
    """
    col = f"{compartment}: Channel {channel}: {stat}"
    if col not in df.columns:
        raise KeyError(f"Column '{col}' not found in CSV while resolving dot-density fallback")
    gmm, separation = _fit_2comp_gmm(df[col].values)

    if gmm is None or stat == "Dot_Density":
        return compartment, stat, gmm, separation, False

    if fallback_channels is not None and channel not in fallback_channels:
        if separation < DOT_DENSITY_FALLBACK_THRESHOLD:
            print(f"  WARNING: Channel {channel}: separation {separation:.2f} on '{col}' "
                  f"(<{DOT_DENSITY_FALLBACK_THRESHOLD:g}, weak/overlapping) -- not a dot-fallback channel "
                  f"(allowed: {list(fallback_channels)}), so keeping this {stat} split; treat these calls "
                  f"as low-confidence")
        return compartment, stat, gmm, separation, False

    # A punctate channel (DLL3) is always called on Dot_Density. Choosing per tumor by
    # separation (or by a fixed cutoff on the intensity split) made the method flip on
    # small changes -- 3591 went from Dot_Density to Cytoplasm Mean after an RBC filter
    # change, and the two pick largely different cells. Overlays showed Cytoplasm-Mean-
    # only positives are mostly spillover from bright clumps next to a cell, while
    # Dot_Density-only positives have puncta inside it. Dot_Density also separated
    # better in every tumor checked. The requested split is still fit and printed for
    # reference.

    dd_col = f"Cell: Channel {channel}: Dot_Density"
    # A column can exist in a pooled (pd.concat'd) dataframe -- pandas fills in the
    # name, NaN-padded -- even when only SOME of the source positions actually have
    # it cached on disk. Checking column presence alone would then treat the whole
    # batch as already covered and skip computing it for the positions that still
    # need it, which then crash later when Stage 3 reads their on-disk CSV directly.
    # Require full (no-NaN) coverage instead.
    thr_col = dot_threshold_col(channel)
    fully_cached = (dd_col in df.columns and not df[dd_col].isna().any()
                    and (on_demand_dot_density_fn is None
                         or (thr_col in df.columns and not df[thr_col].isna().any())))
    if not fully_cached and on_demand_dot_density_fn is not None:
        print(f"  Channel {channel}: separation {separation:.2f} on '{col}' -- no fully-cached "
              f"Dot_Density to compare against, computing it now from the already-segmented image(s) "
              f"(no re-segmentation needed)...")
        result = on_demand_dot_density_fn(channel)
        if result is not None:
            dot_count, dot_density = result
            df[f"Cell: Channel {channel}: Dot_Count"] = dot_count
            df[dd_col] = dot_density

    if dd_col not in df.columns:
        print(f"  Channel {channel}: separation {separation:.2f} on '{col}' -- '{dd_col}' isn't present "
              f"and couldn't be computed on the fly (no label mask/image available); keeping {stat}")
        return compartment, stat, gmm, separation, False

    dd_gmm, dd_separation = _fit_2comp_gmm(df[dd_col].values)
    if dd_gmm is None:
        print(f"  Channel {channel}: separation {separation:.2f} on '{col}' -- Dot_Density "
              f"column exists but has no valid cells; keeping {stat}")
        return compartment, stat, gmm, separation, False

    print(f"  Channel {channel}: calling on Dot_Density (standard for punctate channels): separation "
          f"{dd_separation:.2f} on '{dd_col}' (for reference, {separation:.2f} on '{col}')")
    return "Cell", "Dot_Density", dd_gmm, dd_separation, True


def correct_for_autofluorescence(df, channel, autofluor_channel, compartment, stat,
                                  slope=None, intercept=None):
    """
    Fits target_channel ~ slope * autofluor_channel + intercept across all cells,
    then subtracts the slope*autofluor component (the part of the signal that
    tracks autofluorescence) to get a corrected intensity.

    slope/intercept: pass a pre-fit pair to use a shared correction instead of
    fitting fresh on just this df's own cells -- see fit_pooled_gmms(), which
    pools this fit across every position in a batch for the same reason it
    pools the GMM threshold itself: a sparse marker's bleed-through
    relationship is noisy to estimate from one position's cells alone. None
    (default, and always true for standalone call_and_plot_positivity.py
    usage) fits independently on this df.

    Returns (corrected_values, corrected_col_name, diagnostics_dict). Diagnostics
    include the Pearson r so you can judge whether the correction is doing
    anything meaningful -- a weak r means autofluorescence bleed isn't linearly
    related to whole-cell mean/median intensity here (common when it's driven by
    a handful of punctate granules rather than a smooth per-cell offset), and
    the correction will barely change the values.
    """
    col = f"{compartment}: Channel {channel}: {stat}"
    af_col = f"{compartment}: Channel {autofluor_channel}: {stat}"
    x = df[af_col].values.astype(np.float64)
    y = df[col].values.astype(np.float64)

    if slope is None:
        slope, intercept = np.polyfit(x, y, 1)
    r = np.corrcoef(x, y)[0, 1]

    corrected = np.clip(y - slope * x, a_min=0, a_max=None)
    corrected_col = f"{col}_AFcorrected"

    diagnostics = {"slope": slope, "intercept": intercept, "r": r, "af_col": af_col, "corrected_col": corrected_col}
    return corrected, corrected_col, diagnostics


def compute_granule_burden(df, autofluor_channel, compartment, flag_percentile=0.9):
    """
    Per-cell 'spikiness' of the autofluorescence channel: Std.Dev./Median ratio.
    Punctate autofluorescent granules inflate this a lot more than diffuse,
    uniform autofluorescence does. Cells above the given percentile are flagged
    for manual review, not automatically excluded.
    """
    med_col = f"{compartment}: Channel {autofluor_channel}: Median"
    std_col = f"{compartment}: Channel {autofluor_channel}: Std.Dev."
    med = df[med_col].clip(lower=1)
    burden = df[std_col] / med
    threshold = burden.quantile(flag_percentile)
    flag = burden > threshold
    return burden, flag, threshold


def compute_granule_burden_from_area_column(df, area_col, flag_percentile=0.9):
    """
    Fallback for when there's no dedicated --autofluor_channel: burden as the
    fraction of each cell's whole-cell footprint covered by some other
    per-cell area column from cell_analysis.py -- either 'Granule_Area_Blob'
    (solid debris blobs found by shape in a single channel, see
    segment_granule_blobs() -- preferred, detected directly rather than as a
    segmentation side effect) or 'Granule_Area' (small DAPI-channel objects
    dropped during segmentation, see filter_small_objects() -- last-resort
    fallback). Same idea as compute_granule_burden() above, just sourced from
    segmentation/spatial structure instead of a channel's intensity texture.
    """
    burden = df[area_col] / df["Cell: Area"].clip(lower=1)
    threshold = burden.quantile(flag_percentile)
    flag = burden > threshold
    return burden, flag, threshold


# Columns compute_rbc_burden()'s composite score is built from -- a low DAPI
# mean, a small Cell: Area, and a high Max_Crosschannel_Pixel_Corr (see
# cell_analysis.compute_max_pairwise_channel_corr()) together flag red blood
# cells/debris that a nuclear segmenter still picked up as a "cell": RBCs
# carry no real nucleus (weak DAPI), are small and size-uniform compared to
# real nuclei, and their non-specific signal paints multiple marker channels
# together almost pixel-for-pixel, unlike two independently-stained markers.
RBC_BURDEN_COLUMNS = ("dapi", "area", "corr")

# Absolute DAPI ceiling for an RBC drop, as a fraction of the batch's median nuclear
# DAPI. The DAPI-only GMM gate alone isn't enough: in a tumor with few RBCs (3796) its
# "low" component lands on dim-but-real nuclei, which then got dropped (9.1% of 3796).
# Genuine RBC ghosts sit around 5-15% of the median (1836's RBC-packed vessel: DAPI
# ~40-85 vs median ~500), so 25% keeps every RBC catch in 1836/2006/3441 while cutting
# 3796's drops to 2.6%.
RBC_DAPI_MAX_FRACTION_OF_MEDIAN = 0.25

# Neighbourhood rule: a cell that survives the per-cell RBC call but sits in a
# neighbourhood that is mostly dropped RBCs is excluded too (rbc_call =
# 'rbc_neighborhood'). Inside a packed vessel some RBCs miss the per-cell call
# (clumped RBCs merge into bigger "cells", or their DAPI ghost is a little
# brighter); they glow in every channel, so they got called DLL3+ with very high
# H4AC and inflated 1836 (median/median DLL3+ H4AC 1.076 -> 0.996 with this rule).
# Within RBC_NEIGHBOR_RADIUS_UM of the cell's centroid, at least
# RBC_NEIGHBOR_MIN_COUNT other cells must exist and at least
# RBC_NEIGHBOR_FRACTION of them must be dropped RBCs. On the 15-tumor batch this
# excluded 5.1% of 1836's kept cells, 2.1% of 3600's, and <=2% everywhere else;
# the few nucleated cells it catches sit inside vessel lumens (blood leukocytes).
RBC_NEIGHBOR_RADIUS_UM = 20.0
RBC_NEIGHBOR_FRACTION = 0.5
RBC_NEIGHBOR_MIN_COUNT = 3


def flag_rbc_neighborhood(df, is_rbc, group_col=None, x_col="Centroid_X_um", y_col="Centroid_Y_um",
                          radius_um=RBC_NEIGHBOR_RADIUS_UM, min_fraction=RBC_NEIGHBOR_FRACTION,
                          min_count=RBC_NEIGHBOR_MIN_COUNT):
    """
    Boolean array: True for non-RBC cells whose neighbourhood (other cells within
    radius_um, same image) is at least min_fraction RBCs, with at least min_count
    neighbours. group_col separates images when df pools several positions, since
    centroids from different positions share one coordinate frame. Returns all
    False when centroids are missing.
    """
    from scipy.spatial import cKDTree
    is_rbc = np.asarray(is_rbc, dtype=bool)
    flag = np.zeros(len(df), dtype=bool)
    if x_col not in df.columns or y_col not in df.columns or not is_rbc.any():
        return flag
    groups = df[group_col].values if group_col is not None and group_col in df.columns else np.zeros(len(df))
    xy_all = df[[x_col, y_col]].astype(float).values
    for g in pd.unique(groups):
        idx = np.flatnonzero(groups == g)
        rbc = is_rbc[idx]
        if not rbc.any():
            continue
        xy = xy_all[idx]
        ok = np.isfinite(xy).all(axis=1)
        if ok.sum() < 2:
            continue
        tree = cKDTree(xy[ok])
        sub_idx, sub_rbc = idx[ok], rbc[ok]
        for i, nb in enumerate(tree.query_ball_point(xy[ok], radius_um)):
            if sub_rbc[i]:
                continue
            nb = [j for j in nb if j != i]
            if len(nb) >= min_count and sub_rbc[nb].mean() >= min_fraction:
                flag[sub_idx[i]] = True
    return flag


def _rbc_composite_z(df, dapi_col, area_col="Cell: Area", corr_col="Max_Crosschannel_Pixel_Corr",
                      norm=None):
    """
    Builds the composite RBC-likeness score compute_rbc_burden() fits a GMM
    on: the mean of three z-scored per-cell signals -- dim DAPI, small area,
    and high cross-channel pixel correlation -- each pushed the same
    direction (higher = more RBC-like). Percentile ranks don't work here
    (they're uniform by construction regardless of how lopsided the real
    split is, which breaks badly on a field that's mostly contamination);
    z-scoring against a pooled mean/std and then fitting a GMM lets the data
    itself decide how large each group actually is.

    norm: optional {col: (mean, std)} to reuse (e.g. from the pooled batch)
    instead of computing fresh from `df` -- pass this when scoring one
    position against a model already fit on the whole batch, so a single
    small/skewed position can't shift its own normalization. None (default)
    computes mean/std from `df` itself (used when pooling across the batch
    in the first place).

    Returns (composite_z: pd.Series, norm: {col: (mean, std)} actually used,
    valid: boolean mask of rows with all three inputs present).
    """
    raw = {
        "dapi": -df[dapi_col].astype(float),
        "area": -df[area_col].astype(float),
        "corr": df[corr_col].astype(float),
    }
    valid = np.ones(len(df), dtype=bool)
    for col in RBC_BURDEN_COLUMNS:
        valid &= raw[col].notna().values

    used_norm = {}
    z_parts = []
    for col in RBC_BURDEN_COLUMNS:
        mean, std = norm[col] if norm is not None else (raw[col][valid].mean(), raw[col][valid].std())
        used_norm[col] = (mean, std)
        std_safe = std if std > 1e-9 else 1.0
        z_parts.append((raw[col] - mean) / std_safe)
    composite_z = sum(z_parts) / len(z_parts)
    return composite_z, used_norm, valid


def compute_rbc_burden(df, dapi_channel, dapi_compartment="Nucleus", area_col="Cell: Area",
                        corr_col="Max_Crosschannel_Pixel_Corr", pos_thresh=0.8, neg_thresh=0.2,
                        norm=None, gmm=None):
    """
    Fits (or reuses) a 2-component GMM on the composite RBC-likeness score
    from _rbc_composite_z() and calls each cell 'rbc' / 'real' / 'ambiguous'
    at the same pos_thresh/neg_thresh convention used for marker-channel
    positivity calling. Intended to be called POOLED across a whole batch
    (see fit_pooled_rbc_model()) -- RBC contamination is a field-level/tumor-
    level phenomenon whose fraction varies a lot position to position (one
    field can be ~90% contaminated, the next clean), so pooling gives one
    stable model instead of a separate, noisier guess per position -- the
    same reasoning fit_pooled_gmms() already applies to sparse markers.

    gmm/norm: pass a previously-fit GMM and normalization (from
    fit_pooled_rbc_model()) to classify a single position against the
    pooled model instead of fitting fresh here. Fits fresh on `df` itself if
    both are None (standalone/no-pooling fallback -- only as reliable as
    this one position's own cell count; prefer the pooled path).

    Returns (call: array of 'rbc'/'real'/'ambiguous'/'' [unscored], p_rbc:
    array of probabilities, gmm, norm, separation). separation is NaN and
    gmm is None if corr_col isn't in df at all (older *_cells.csv predating
    this feature -- see add_rbc_score.py) or there weren't enough valid
    cells to fit.
    """
    dapi_col = f"{dapi_compartment}: Channel {dapi_channel}: Mean"
    call = np.full(len(df), "", dtype=object)
    p_rbc = np.full(len(df), np.nan)

    if corr_col not in df.columns or dapi_col not in df.columns:
        return call, p_rbc, None, norm, float("nan")

    composite_z, used_norm, valid = _rbc_composite_z(df, dapi_col, area_col, corr_col, norm=norm)
    if valid.sum() < 2:
        return call, p_rbc, None, used_norm, float("nan")

    x = composite_z[valid].values.reshape(-1, 1)
    if gmm is None:
        gmm = GaussianMixture(n_components=2, random_state=0, n_init=10).fit(x)

    order = np.argsort(gmm.means_.flatten())
    real_idx, rbc_idx = order[0], order[1]  # higher composite_z = more RBC-like
    m_real, m_rbc = gmm.means_[real_idx, 0], gmm.means_[rbc_idx, 0]
    s_real, s_rbc = np.sqrt(gmm.covariances_[real_idx, 0, 0]), np.sqrt(gmm.covariances_[rbc_idx, 0, 0])
    separation = abs(m_rbc - m_real) / (0.5 * (s_real + s_rbc))

    probs = gmm.predict_proba(x)
    p_rbc_valid = probs[:, rbc_idx]
    p_rbc[valid] = p_rbc_valid
    call[valid] = np.select(
        [p_rbc_valid > pos_thresh, p_rbc_valid < neg_thresh],
        ["rbc", "real"],
        default="ambiguous",
    )
    return call, p_rbc, gmm, used_norm, separation


def fit_pooled_rbc_model(csv_paths, dapi_channel, dapi_compartment="Nucleus",
                          area_col="Cell: Area", corr_col="Max_Crosschannel_Pixel_Corr",
                          pos_thresh=0.8, neg_thresh=0.2):
    """
    Pools cells across every position's *_cells.csv in csv_paths and fits
    the RBC-burden GMM once on the whole batch -- see compute_rbc_burden()
    for why pooling matters here. Returns a dict {"gmm", "norm", "separation",
    "dapi_channel", "dapi_compartment", "area_col", "corr_col", "pos_thresh",
    "neg_thresh"} ready to pass as drop_rbc_cells()'s model= (and therefore
    run()'s pooled_rbc_model=), or None if corr_col isn't present in this
    batch at all (every position predates this feature -- see
    add_rbc_score.py to retrofit it without a full re-segmentation).
    """
    frames = []
    for p in csv_paths:
        try:
            frame = pd.read_csv(p)
        except Exception as e:
            print(f"  Skipping {p} while pooling for RBC-burden fitting: {e}")
            continue
        if len(frame):
            frames.append(frame)
    if not frames:
        return None
    pooled = pd.concat(frames, ignore_index=True)
    if corr_col not in pooled.columns:
        print(f"  '{corr_col}' not found -- these *_cells.csv predate RBC-burden detection "
              f"(see add_rbc_score.py to retrofit it without re-segmenting). Skipping RBC exclusion.")
        return None

    _, _, gmm, norm, separation = compute_rbc_burden(
        pooled, dapi_channel, dapi_compartment, area_col, corr_col, pos_thresh, neg_thresh,
    )
    if gmm is None:
        print("  Not enough valid cells to fit an RBC-burden model -- skipping RBC exclusion.")
        return None

    # DAPI gate: a second, DAPI-only 2-component GMM on log1p(nuclear DAPI), pooled
    # the same way. A cell is only dropped if the composite score calls it 'rbc' AND
    # it confidently sits in the near-background DAPI component. Without this gate,
    # real but somewhat dimmer nuclei carrying bright punctate/granular signal (which
    # lights up several channels together and so scores high on cross-channel
    # correlation) were being dropped -- e.g. 25% of 3796, largely DLL3-rich cells,
    # vs 9% with the gate, while 1836's genuine RBC-packed vessel was caught either way.
    dapi_col = f"{dapi_compartment}: Channel {dapi_channel}: Mean"
    dapi_vals = pooled[dapi_col].astype(float)
    dapi_vals = np.log1p(dapi_vals[dapi_vals.notna()].clip(lower=0)).values.reshape(-1, 1)
    dapi_gmm = GaussianMixture(n_components=2, random_state=0, n_init=10).fit(dapi_vals) \
        if len(dapi_vals) >= 2 else None

    dapi_median = float(pooled[dapi_col].astype(float).median())
    model = {
        "gmm": gmm, "norm": norm, "separation": separation, "dapi_gmm": dapi_gmm,
        "dapi_max_for_drop": RBC_DAPI_MAX_FRACTION_OF_MEDIAN * dapi_median,
        "dapi_channel": dapi_channel, "dapi_compartment": dapi_compartment,
        "area_col": area_col, "corr_col": corr_col,
        "pos_thresh": pos_thresh, "neg_thresh": neg_thresh,
    }
    scored, _ = drop_rbc_cells(pooled, model, drop=False, neighborhood=False)
    n_composite = int((scored["rbc_call"] == "rbc").sum() + (scored["rbc_call"] == "rbc_like_nucleated").sum())
    n_rbc = int((scored["rbc_call"] == "rbc").sum())
    print(f"  Pooled RBC-burden model (across {len(csv_paths)} position(s), {len(pooled)} cells): "
          f"separation={separation:.2f}, {n_rbc}/{len(pooled)} cells called 'rbc' "
          f"({100 * n_rbc / len(pooled):.1f}%; {n_composite - n_rbc} more scored RBC-like but kept "
          f"because their DAPI isn't near background; drop ceiling DAPI < "
          f"{model['dapi_max_for_drop']:.0f} = {RBC_DAPI_MAX_FRACTION_OF_MEDIAN:g} x median {dapi_median:.0f})")
    return model


def drop_rbc_cells(df, model, drop=True, group_col=None, neighborhood=True):
    """
    Classifies df's cells against a pooled RBC-burden model (from
    fit_pooled_rbc_model(); None skips this entirely, e.g. older data
    without Max_Crosschannel_Pixel_Corr) and, if drop (default True -- this
    runs by default, not opt-in), removes rows confidently called 'rbc'.
    When the model carries a DAPI gate ('dapi_gmm'), a composite 'rbc' call
    only stands if the cell's nuclear DAPI is also confidently in the
    near-background component AND below 'dapi_max_for_drop' (see
    RBC_DAPI_MAX_FRACTION_OF_MEDIAN); otherwise it's relabeled
    'rbc_like_nucleated' and kept.
    Remaining cells whose neighbourhood is mostly 'rbc' cells are then called
    'rbc_neighborhood' and dropped too (see flag_rbc_neighborhood();
    group_col names the per-image column when df pools several positions).
    Cells called 'ambiguous' are kept either way, same spirit as marker-
    channel calling's ambiguous zone -- only a confident call acts on
    anything. Always adds 'rbc_probability'/'rbc_call' columns when a model
    is available, even if drop is False, so the calls are visible in the
    saved CSV for review.

    Returns (df, n_dropped).
    """
    if model is None:
        return df, 0
    call, p_rbc, _, _, _ = compute_rbc_burden(
        df, model["dapi_channel"], model["dapi_compartment"], model["area_col"], model["corr_col"],
        model["pos_thresh"], model["neg_thresh"], norm=model["norm"], gmm=model["gmm"],
    )
    df = df.copy()
    dapi_gmm = model.get("dapi_gmm")
    if dapi_gmm is not None:
        dapi_col = f"{model['dapi_compartment']}: Channel {model['dapi_channel']}: Mean"
        dapi = df[dapi_col].astype(float)
        p_bg = np.full(len(df), np.nan)
        ok = dapi.notna().values
        if ok.any():
            low_idx = int(np.argmin(dapi_gmm.means_.ravel()))
            p_bg[ok] = dapi_gmm.predict_proba(np.log1p(dapi[ok].clip(lower=0)).values.reshape(-1, 1))[:, low_idx]
        df["dapi_background_probability"] = p_bg
        near_bg = p_bg > model["pos_thresh"]
        dapi_max = model.get("dapi_max_for_drop")
        if dapi_max is not None and np.isfinite(dapi_max):
            near_bg &= (dapi < dapi_max).values
        call = np.where((call == "rbc") & ~near_bg, "rbc_like_nucleated", call)
    if neighborhood:
        near_rbc = flag_rbc_neighborhood(df, call == "rbc", group_col=group_col)
        call = np.where(near_rbc, "rbc_neighborhood", call)
    df["rbc_probability"] = p_rbc
    df["rbc_call"] = call
    if not drop:
        return df, 0
    is_rbc = np.isin(call, ("rbc", "rbc_neighborhood"))
    n_dropped = int(is_rbc.sum())
    if n_dropped:
        df = df.loc[~is_rbc].reset_index(drop=True)
    return df, n_dropped


def plot_overlay(image, ch_index, df, call_col, title, out_path,
                  label_mask=None, id_col="Cell_ID", x_col=None, y_col=None):
    """
    image: full (C, Y, X) array. ch_index: 0-based channel to display.
    df must have call_col ('positive'/'negative'/'ambiguous').

    If label_mask is given (an integer array where each cell's pixels equal its
    id_col value, e.g. the *_cell_labels.tif saved by cell_analysis.py), each
    cell's actual segmented footprint is filled with its call color. Otherwise
    falls back to open circles at (x_col, y_col) -- used for CSVs (e.g. from
    QuPath) that don't have a corresponding Python-side label mask.
    """
    channel_img = image[ch_index].astype(np.float32)
    lo, hi = np.percentile(channel_img, [1, 99.5])
    disp = np.clip((channel_img - lo) / max(hi - lo, 1e-6), 0, 1)

    fig, ax = plt.subplots(figsize=(10, 10))
    ax.imshow(disp, cmap="gray")

    if label_mask is not None:
        overlay = np.zeros((*disp.shape, 4))
        for call_value, rgb in CALL_COLORS.items():
            ids = df.loc[df[call_col] == call_value, id_col].values
            if len(ids):
                overlay[np.isin(label_mask, ids)] = (*rgb, 0.5)
        ax.imshow(overlay)
        handles = [
            mpatches.Patch(color=rgb, label=f"{call_value.capitalize()} (n={(df[call_col] == call_value).sum()})")
            for call_value, rgb in CALL_COLORS.items()
        ]
        ax.legend(handles=handles, loc="upper right", framealpha=0.9)
    else:
        for call_value, rgb in CALL_COLORS.items():
            sub = df[df[call_col] == call_value]
            ax.scatter(sub[x_col], sub[y_col], s=25, facecolors="none", edgecolors=[rgb],
                       linewidths=1.2, label=f"{call_value.capitalize()} (n={len(sub)})")
        ax.legend(loc="upper right", framealpha=0.9)

    ax.set_title(title)
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_histogram(df, col, stats, call_col, title, out_path):
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.hist(df[col], bins=40, color="#4C72B0", alpha=0.8)
    ax.axvline(stats["threshold_raw"], color="red", linestyle="--",
               label=f"GMM midpoint = {stats['threshold_raw']:.0f}")
    n_pos = (df[call_col] == "positive").sum()
    ax.set_title(f"{title}\n{n_pos} positive")
    ax.set_xlabel(f"{col} (raw intensity)")
    ax.set_ylabel("Cell count")
    ax.legend(loc="upper right")

    sep = stats["separation"]
    quality = "well separated" if sep > 2 else ("moderate" if sep > 1 else "weak/overlapping")
    ax.text(
        0.02, 0.98, f"Separation: {sep:.2f}\n({quality})",
        transform=ax.transAxes, ha="left", va="top", fontsize=10,
        bbox=dict(boxstyle="round", facecolor="white", edgecolor="gray", alpha=0.9),
    )

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def resolve_channels_and_compartment_from_n_channels(n_channels, channels, compartment,
                                                       dapi_channel, autofluor_channel):
    """Pure (no I/O) core of resolve_channels_and_compartment() below -- split out so callers that
    already have the image loaded (run()) don't have to read it a second time just for this."""
    if dapi_channel is None:
        dapi_channel = n_channels  # DAPI is almost always acquired last
    if channels is None:
        channels = [c for c in range(1, n_channels + 1) if c != dapi_channel and c != autofluor_channel]
        print(f"--channels not given -- defaulting to every channel except DAPI ({dapi_channel}) and "
              f"autofluorescence ({autofluor_channel}): {channels}")

    if isinstance(compartment, str) or len(compartment) == 1:
        single = compartment if isinstance(compartment, str) else compartment[0]
        compartment_by_channel = {ch: single for ch in channels}
    elif len(compartment) == len(channels):
        compartment_by_channel = dict(zip(channels, compartment))
    else:
        raise ValueError(f"Got {len(compartment)} compartment(s) for {len(channels)} channel(s) -- "
                          "pass either one compartment (used for all channels) or exactly one per channel")

    return dapi_channel, channels, compartment_by_channel


def resolve_stat_by_channel(stat, channels):
    """
    Same "one value applied to every channel, or one value per channel,
    matched positionally" pattern as compartment (see
    resolve_channels_and_compartment_from_n_channels()) -- lets a channel
    that's genuinely punctate (e.g. DLL3) use Dot_Count while other channels
    keep using Mean/Median, all from one --stat flag.
    """
    if isinstance(stat, str) or len(stat) == 1:
        single = stat if isinstance(stat, str) else stat[0]
        return {ch: single for ch in channels}
    elif len(stat) == len(channels):
        return dict(zip(channels, stat))
    else:
        raise ValueError(f"Got {len(stat)} stat(s) for {len(channels)} channel(s) -- "
                          "pass either one stat (used for all channels) or exactly one per channel")


def resolve_channels_and_compartment(image_path, channels, compartment, dapi_channel, autofluor_channel):
    """
    Shared defaulting logic used by both run() (single position) and
    fit_pooled_gmms() (whole-folder pooling), so a batch's channel/compartment
    choice is resolved identically and only printed once per batch rather
    than once per position.

    Returns (dapi_channel, channels, compartment_by_channel) -- dapi_channel
    and channels are concrete (never None) after this; compartment_by_channel
    maps each channel to its own compartment string.
    """
    image = tifffile.imread(image_path)
    if image.ndim != 3:
        raise ValueError(f"Expected a (channel, y, x) image, got shape {image.shape}")
    return resolve_channels_and_compartment_from_n_channels(
        image.shape[0], channels, compartment, dapi_channel, autofluor_channel
    )


def _compute_and_cache_dot_density(frame, csv_path, label_mask_path, image_path, channel,
                                    granule_blob_channel, threshold_abs=None):
    """
    Computes Cell: Channel {channel}: Dot_Count/Dot_Density for every cell in
    `frame` (one position's already-loaded *_cells.csv dataframe), reusing
    the saved label mask + preprocessed image (see
    cell_analysis.compute_dot_density_for_image() -- no re-segmentation).
    Adds the columns to `frame` in place AND writes `frame` back to
    csv_path, so this is cached on disk for any future run too (matching
    this pipeline's Stage 1 caching philosophy elsewhere, and equivalent to
    having run add_dot_density.py on this file). Returns (dot_count, dot_density).
    """
    cell_labels = tifffile.imread(label_mask_path)
    image = tifffile.imread(image_path)
    pixel_size_um = preprocess.get_pixel_size_um(image_path)
    label_ids = frame["Cell_ID"].values.astype(int)

    dot_count, dot_density = cell_analysis.compute_dot_density_for_image(
        image, cell_labels, label_ids, frame["Cell: Area"].values, channel,
        granule_blob_channel=granule_blob_channel, pixel_size_um=pixel_size_um,
        puncta_log_threshold_abs=threshold_abs,
    )
    frame[f"Cell: Channel {channel}: Dot_Count"] = dot_count
    frame[f"Cell: Channel {channel}: Dot_Density"] = dot_density
    frame[dot_threshold_col(channel)] = threshold_abs if threshold_abs is not None else np.nan
    frame.to_csv(csv_path, index=False)
    print(f"    Computed + cached Dot_Density for channel {channel} in {os.path.basename(csv_path)}")
    return dot_count, dot_density


def dot_threshold_col(channel):
    return f"Cell: Channel {channel}: Dot_Threshold"


def _dot_density_worker(csv_path, label_path, image_path, channel, granule_blob_channel, threshold_abs):
    # Re-reads the CSV inside the worker rather than shipping the parent's frame over.
    try:
        frame = pd.read_csv(csv_path)
        dc, dd = _compute_and_cache_dot_density(
            frame, csv_path, label_path, image_path, channel, granule_blob_channel, threshold_abs
        )
        return csv_path, np.asarray(dc), np.asarray(dd), None
    except Exception as e:
        return csv_path, None, None, f"{type(e).__name__}: {e}"


def _log_max_worker(image_path, channel):
    try:
        image = tifffile.imread(image_path)
        pixel_size_um = preprocess.get_pixel_size_um(image_path)
        return cell_analysis.log_response_max(
            image[channel - 1],
            cell_analysis.PUNCTA_MIN_DIAMETER_UM / pixel_size_um,
            cell_analysis.PUNCTA_MAX_DIAMETER_UM / pixel_size_um,
        )
    except Exception:
        return None


DOT_THRESHOLD_CALIBRATION_SAMPLE = 60


def calibrate_tumor_dot_threshold(image_paths, channel, workers=1, max_tasks_per_worker=25,
                                  sample_size=DOT_THRESHOLD_CALIBRATION_SAMPLE):
    """
    One absolute LoG cutoff for a whole tumor/batch: PUNCTA_LOG_THRESHOLD_REL x
    the MEDIAN per-image max LoG response over an evenly spaced sample of
    positions. Keeps roughly the old per-image sensitivity for a typical field,
    but every field now shares the same cutoff -- see
    cell_analysis.log_response_max() for why. The median (not mean/max) keeps a
    few artifact-heavy fields from dragging the shared cutoff up.
    """
    paths = [p for p in image_paths if p and os.path.exists(p)]
    if not paths:
        return None
    idx = np.unique(np.linspace(0, len(paths) - 1, min(sample_size, len(paths))).round().astype(int))
    sample = [paths[i] for i in idx]
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=workers, max_tasks_per_child=max_tasks_per_worker,
    ) as pool:
        maxima = [m for m in pool.map(_log_max_worker, sample, [channel] * len(sample)) if m is not None]
    if not maxima:
        return None
    maxima = np.asarray(maxima)
    threshold = cell_analysis.PUNCTA_LOG_THRESHOLD_REL * float(np.median(maxima))
    print(f"    Per-tumor Dot_Density cutoff for channel {channel}: {threshold:.5g} "
          f"(= {cell_analysis.PUNCTA_LOG_THRESHOLD_REL} x median max-LoG {np.median(maxima):.5g} over "
          f"{len(maxima)} sampled positions; per-image max ranged {maxima.min():.5g}-{maxima.max():.5g})")
    return threshold


def _make_pooled_on_demand_fn(frames, csv_paths, label_mask_paths, image_paths, granule_blob_channel,
                               kept_rows=None, workers=1, max_tasks_per_worker=25):
    """
    Builds the on_demand_dot_density_fn resolve_compartment_stat_with_dot_
    density_fallback() expects, for the pooled (multi-position) case --
    computes + caches Dot_Density for every position that lacks it, and
    concatenates the results in the same row order `frames` was concatenated
    in to build the pooled dataframe. Returns NaN for a position whose label
    mask or image is missing, so one missing file degrades gracefully instead
    of failing the whole batch.

    kept_rows: row indices (into the full concatenation of `frames`) that
    survived into the pooled dataframe -- e.g. after RBC exclusion -- so the
    returned arrays line up with it. None means every row was kept.

    Positions are computed in a recycled ProcessPoolExecutor (always, even at
    workers=1): each one runs LoG blob detection on a full-size image, which
    is single-threaded and slow, and repeated large tifffile reads in one
    long-lived process can fail an allocation partway through a big batch.
    """
    def fn(channel):
        if label_mask_paths is None or image_paths is None:
            return None
        dd_col = f"Cell: Channel {channel}: Dot_Density"
        dc_col = f"Cell: Channel {channel}: Dot_Count"
        thr_col = dot_threshold_col(channel)
        results = {}
        to_compute = []
        for frame, csv_path, label_path, image_path in zip(frames, csv_paths, label_mask_paths, image_paths):
            # Only reuse a cache made with a per-tumor cutoff (thr_col present) -- older
            # per-image-relative counts aren't comparable across fields.
            if (dd_col in frame.columns and not frame[dd_col].isna().any()
                    and thr_col in frame.columns and not frame[thr_col].isna().any()):
                results[csv_path] = (frame[dc_col].values, frame[dd_col].values)
            elif not label_path or not image_path or not os.path.exists(label_path) or not os.path.exists(image_path):
                print(f"    Skipping on-the-fly Dot_Density for {os.path.basename(csv_path)}: "
                      f"missing label mask or image")
            else:
                to_compute.append((csv_path, label_path, image_path))

        if to_compute:
            if results:
                # Mixed batch: some positions already carry a per-tumor cutoff -- reuse it
                # so the whole tumor stays on one cutoff.
                threshold_abs = float(next(
                    f[thr_col].iloc[0] for f, c in zip(frames, csv_paths)
                    if c in results and len(f)
                ))
                print(f"    Reusing this batch's existing per-tumor Dot_Density cutoff for channel "
                      f"{channel}: {threshold_abs:.5g}")
            else:
                threshold_abs = calibrate_tumor_dot_threshold(
                    image_paths, channel, workers=workers, max_tasks_per_worker=max_tasks_per_worker,
                )
            print(f"    Computing Dot_Density for channel {channel} on {len(to_compute)} position(s) "
                  f"with {workers} worker(s) (recycled every {max_tasks_per_worker})...")
            with concurrent.futures.ProcessPoolExecutor(
                max_workers=workers, max_tasks_per_child=max_tasks_per_worker,
            ) as pool:
                futures = [pool.submit(_dot_density_worker, c, l, i, channel, granule_blob_channel,
                                       threshold_abs)
                           for c, l, i in to_compute]
                for n_done, future in enumerate(concurrent.futures.as_completed(futures), 1):
                    csv_path, dc, dd, err = future.result()
                    if err:
                        print(f"    Failed computing on-the-fly Dot_Density for "
                              f"{os.path.basename(csv_path)}: {err}")
                    else:
                        results[csv_path] = (dc, dd)
                    if n_done % 100 == 0 or n_done == len(to_compute):
                        print(f"    ...{n_done}/{len(to_compute)} positions done")

        dot_counts, dot_densities = [], []
        for frame, csv_path in zip(frames, csv_paths):
            dc, dd = results.get(csv_path, (None, None))
            if dc is None or len(dc) != len(frame):
                dc, dd = np.full(len(frame), np.nan), np.full(len(frame), np.nan)
            dot_counts.append(dc)
            dot_densities.append(dd)
        all_dc, all_dd = np.concatenate(dot_counts), np.concatenate(dot_densities)
        if kept_rows is not None:
            all_dc, all_dd = all_dc[kept_rows], all_dd[kept_rows]
        return all_dc, all_dd
    return fn


def fit_pooled_gmms(csv_paths, channels, compartment_by_channel, stat_by_channel,
                     label_mask_paths=None, image_paths=None, granule_blob_channel=None,
                     autofluor_channel=None, dapi_channel=None, rbc_drop=True,
                     workers=1, max_tasks_per_worker=25,
                     dot_fallback_channels=DEFAULT_DOT_FALLBACK_CHANNELS):
    """
    Fits one shared 2-component GMM per channel, on cells pooled across every
    position's *_cells.csv in csv_paths, for run_full_pipeline.py to reuse
    across all of a folder's positions via call_channel_positivity()'s `gmm`
    param.

    dapi_channel/rbc_drop: before any of the per-channel fitting below, pools
    an RBC-burden model (see fit_pooled_rbc_model()) and -- when rbc_drop is
    true, the default -- drops cells it confidently calls 'rbc' from the
    pooled population these channel GMMs are fit on. This has to happen
    FIRST, not as a post-hoc filter like compute_granule_burden()'s (whose
    own "negligible effect" reasoning doesn't hold here -- RBC contamination
    can be the majority of a field, not under 1%): fitting a marker's pooled
    GMM on a population still full of RBC-driven false "positive" cells
    would shift that channel's threshold for every position sharing this
    pool, not just the contaminated ones. dapi_channel=None (e.g. an older
    call site that hasn't been updated) skips RBC exclusion entirely rather
    than guessing which channel is DAPI.

    label_mask_paths/image_paths: optional lists, same length/order as
    csv_paths -- each position's *_cell_labels.tif and preprocessed
    MAX_BGSUB_*.tif. Lets resolve_compartment_stat_with_dot_density_
    fallback() compute Dot_Density on the fly for a weakly-separated channel
    that doesn't have it cached yet (see _make_pooled_on_demand_fn()),
    instead of just warning. None (default) disables on-the-fly computation.

    granule_blob_channel: passed through to the on-the-fly computation so it
    excludes the same debris pixels run_full_pipeline.py's --granule_blob_channel
    would have excluded at Stage 1.

    autofluor_channel: 1-based channel number of a dedicated autofluorescence
    channel, if any. When given, every other channel's spectral correction
    (see correct_for_autofluorescence()) is ALSO fit once, pooled across
    every position, instead of independently per position at calling time --
    the same statistical-power argument for pooling the GMM threshold below
    applies just as much to the correction's slope/intercept: a sparse
    marker's bleed-through relationship is noisy to estimate from one
    position's cells alone. The GMM is then fit on the pooled AF-corrected
    values rather than the raw ones. None (default) disables AF correction
    entirely, same as not passing --autofluor_channel.

    Why: a 2-component GMM fit independently on just one position's own cells
    assumes that position has enough of its own cells to reveal a real
    bimodal positive/negative split. For a sparse marker, many individual
    positions won't -- the fit still succeeds, but on an actually-unimodal
    population it just carves an arbitrary split out of noise (near-zero
    separation, most cells landing in "ambiguous"). Pooling across every
    position in the folder borrows statistical power from the whole batch,
    where a true positive population -- rare in any one field of view -- is
    much more likely to be large enough to detect reliably. This applies
    just as much to Dot_Count (see cell_analysis.py's puncta counting) as it
    does to Mean/Median intensity -- a single position's raw Dot_Count
    distribution is often a smooth, unimodal, monotonically decaying count
    distribution with no real gap in it, so a per-position fit on it carves
    an arbitrary split exactly the same way.

    stat_by_channel: {channel: stat} -- see resolve_stat_by_channel(). Lets a
    genuinely punctate channel pool on Dot_Count while others pool on
    Mean/Median, in the same call.

    Uses each CSV's raw (pre-granule-drop) cells for simplicity; the granule
    burden filter typically drops well under 1% of cells (see
    call_and_plot_positivity.py's own per-position dropping), so this has a
    negligible effect on the pooled fit.

    compartment_by_channel/stat_by_channel are mutated in place when a
    channel's separation triggers resolve_compartment_stat_with_dot_density_
    fallback() (see that function) -- callers that keep using these same
    dict objects afterwards (run_full_pipeline.py does) automatically pick
    up the switched (compartment, stat) for every subsequent per-position
    call, with no separate plumbing needed.

    Returns ({channel: fitted sklearn GaussianMixture}, {channel: AF-correction
    diagnostics dict from correct_for_autofluorescence()}, pooled_rbc_model).
    The second dict is empty unless autofluor_channel is given. pooled_rbc_model
    is fit_pooled_rbc_model()'s return (or None -- see above). Pass the first
    straight to run()'s pooled_gmms=; the second to its pooled_af_params=; the
    third to its pooled_rbc_model= -- so Stage 3 reuses the exact same shared
    fits instead of refitting per position.
    """
    if label_mask_paths is not None and len(label_mask_paths) != len(csv_paths):
        raise ValueError("label_mask_paths must be the same length as csv_paths")
    if image_paths is not None and len(image_paths) != len(csv_paths):
        raise ValueError("image_paths must be the same length as csv_paths")

    frames, kept_csv_paths, kept_label_paths, kept_image_paths = [], [], [], []
    for i, p in enumerate(csv_paths):
        try:
            frame = pd.read_csv(p)
        except Exception as e:
            print(f"  Skipping {p} while pooling for GMM fitting: {e}")
            continue
        frame["_pool_src"] = len(frames)
        frames.append(frame)
        kept_csv_paths.append(p)
        kept_label_paths.append(label_mask_paths[i] if label_mask_paths is not None else None)
        kept_image_paths.append(image_paths[i] if image_paths is not None else None)
    if not frames:
        raise ValueError("No readable *_cells.csv files to pool for GMM fitting")
    pooled = pd.concat(frames, ignore_index=True)
    pooled["_pool_row"] = np.arange(len(pooled))

    pooled_rbc_model = fit_pooled_rbc_model(kept_csv_paths, dapi_channel) if dapi_channel is not None else None
    if pooled_rbc_model is not None:
        pooled, n_dropped = drop_rbc_cells(pooled, pooled_rbc_model, drop=rbc_drop, group_col="_pool_src")
        if rbc_drop and n_dropped:
            print(f"  Dropped {n_dropped}/{n_dropped + len(pooled)} pooled cells called 'rbc' or 'rbc_neighborhood' "
                  f"before fitting marker-channel GMMs")
    pooled = pooled.drop(columns="_pool_src")
    kept_rows = pooled.pop("_pool_row").values

    on_demand_fn = _make_pooled_on_demand_fn(
        frames, kept_csv_paths, kept_label_paths, kept_image_paths, granule_blob_channel,
        kept_rows=kept_rows, workers=workers, max_tasks_per_worker=max_tasks_per_worker,
    )

    gmms = {}
    af_params = {}
    for ch in channels:
        compartment, stat = compartment_by_channel[ch], stat_by_channel[ch]
        col = f"{compartment}: Channel {ch}: {stat}"
        if col not in pooled.columns:
            raise KeyError(f"'{col}' not found while pooling for channel {ch} -- available columns "
                            f"include: {[c for c in pooled.columns if f'Channel {ch}' in c]}")

        final_compartment, final_stat, gmm, separation, fell_back = \
            resolve_compartment_stat_with_dot_density_fallback(
                pooled, ch, compartment, stat, on_demand_dot_density_fn=on_demand_fn,
                fallback_channels=dot_fallback_channels,
            )
        if gmm is None:
            raise ValueError(f"No valid cells to fit a pooled GMM for channel {ch} on '{col}'")
        if fell_back:
            compartment_by_channel[ch] = final_compartment
            stat_by_channel[ch] = final_stat

        final_col = f"{final_compartment}: Channel {ch}: {final_stat}"

        if autofluor_channel is not None and ch != autofluor_channel:
            corrected, corrected_col, diag = correct_for_autofluorescence(
                pooled, ch, autofluor_channel, final_compartment, final_stat
            )
            pooled[corrected_col] = corrected
            gmm, separation = _fit_2comp_gmm(corrected)
            if gmm is None:
                raise ValueError(f"No valid cells to fit a pooled AF-corrected GMM for channel {ch}")
            af_params[ch] = diag
            final_col = corrected_col
            print(f"  AF correction (pooled across {len(csv_paths)} position(s)): "
                  f"{diag['af_col']} -> r={diag['r']:.2f}, slope={diag['slope']:.3f}"
                  f"  ({'meaningful relationship' if abs(diag['r']) > 0.3 else 'weak/negligible -- correction will barely change values'})")

        gmms[ch] = gmm
        n_nan = pooled[final_col].isna().sum()
        n_valid = len(pooled) - n_nan
        nan_note = f", dropped {n_nan} NaN (fully debris-excluded compartment)" if n_nan else ""
        print(f"Pooled GMM for channel {ch} ({final_col}): fit on {n_valid} cells across "
              f"{len(csv_paths)} position(s){nan_note}, separation={separation:.2f}")
    return gmms, af_params, pooled_rbc_model


def run(csv_path, image_path, compartment, stat,
        output_dir, pos_thresh, neg_thresh, channels=None, dapi_channel=None, autofluor_channel=None,
        granule_flag_percentile=0.9, granule_drop_threshold=0.5, label_mask_path=None, pooled_gmms=None,
        granule_blob_channel=None, pooled_af_params=None, pooled_rbc_model=None, rbc_drop=True,
        dot_fallback_channels=DEFAULT_DOT_FALLBACK_CHANNELS):
    """
    pooled_rbc_model: from fit_pooled_gmms()'s third return value -- reused
    here (default True rbc_drop) to drop this position's own cells called
    'rbc' against that shared, pooled model, exactly matching whatever
    fit_pooled_gmms() already excluded from the marker-channel GMM fits
    themselves. None falls back to fitting a model fresh on just this one
    position's cells (standalone usage without fit_pooled_gmms, e.g. the
    plain --csv/--image CLI) -- only as reliable as this position's own
    cell count, same caveat as every other per-position-fallback in this
    file. Either way, skipped entirely (no columns added) if
    Max_Crosschannel_Pixel_Corr isn't in this CSV at all (see
    cell_analysis.compute_max_pairwise_channel_corr() / add_rbc_score.py).
    rbc_drop=False keeps the 'rbc_call'/'rbc_probability' columns for review
    but calls positivity on every cell regardless -- see drop_rbc_cells().

    granule_blob_channel: only used for the standalone (no pooled_gmms)
    weak-separation fallback -- lets it compute Dot_Density on the fly with
    the same debris exclusion as --granule_blob_channel would have applied
    at Stage 1. Has no other effect (granule burden flagging/dropping above
    still works the same way regardless, via existing CSV columns or
    autofluor_channel).

    channels: 1-based channel numbers to call positivity for; None = every
    channel in the image except dapi_channel and autofluor_channel (the usual
    case -- every marker channel gets called).

    compartment: either a single "Nucleus"/"Cytoplasm"/"Cell" applied to every
    entry in `channels`, or a list the same length as `channels` giving each
    channel its own compartment (matched positionally).

    stat: either a single stat ("Mean"/"Median"/"Dot_Count"/"Dot_Density") applied to every
    entry in `channels`, or a list the same length as `channels` giving each
    channel its own stat (matched positionally) -- see resolve_stat_by_channel().
    Lets a genuinely punctate channel (e.g. DLL3) use Dot_Count while others
    keep using Mean/Median.

    granule_drop_threshold: cells with granule_burden above this are dropped
    entirely (excluded from positivity calling, overlays, and the output
    CSV) rather than just flagged -- None disables dropping (flag only). Only
    a literal area fraction (0-1) when using the --autofluor_channel-free
    debris-mask fallback (see compute_granule_burden_from_debris_mask); with
    --autofluor_channel, granule_burden is a Std.Dev./Median ratio instead,
    so the same numeric cutoff means "spikiness above this", not "% of area".

    pooled_gmms: {channel: fitted GaussianMixture} from fit_pooled_gmms() --
    if a channel has an entry here, its threshold comes from that shared,
    pooled-across-positions model instead of being fit fresh on just this
    position's own cells. See fit_pooled_gmms() for why that matters.

    pooled_af_params: {channel: diagnostics dict} from fit_pooled_gmms(),
    giving the shared (pooled-across-positions) slope/intercept for that
    channel's autofluorescence correction. If a channel has an entry here,
    its AF correction reuses that shared fit instead of fitting fresh on
    just this position's own cells, and pooled_gmms[channel] (already fit on
    the correspondingly pooled AF-corrected values) is kept rather than
    discarded. None/missing-channel falls back to the old per-position fit.
    """
    os.makedirs(output_dir, exist_ok=True)
    name = os.path.splitext(os.path.basename(csv_path))[0]

    # cell_analysis.py writes a literally columnless (0-byte) CSV when an image
    # has zero segmented cells (e.g. an off-tissue/empty field of view) -- see
    # analyze_image()'s n_cells == 0 early returns. That's a different, earlier
    # case than cells being dropped later in THIS function (e.g. entirely
    # granule debris), which already produces a proper header-only CSV and is
    # handled further below. Here there's no column to even read, so catch it
    # before touching any column and skip straight to writing empty outputs.
    try:
        df = pd.read_csv(csv_path)
    except pd.errors.EmptyDataError:
        print(f"{name}: 0 segmented cells in this image -- skipping positivity calling and "
              f"QC overlays, writing an empty calls/summary CSV instead.")
        empty_calls = pd.DataFrame(columns=["Cell_ID"])
        out_csv = os.path.join(output_dir, f"{name}_calls.csv")
        empty_calls.to_csv(out_csv, index=False)
        summary_df = pd.DataFrame(columns=["channel", "column_used", "separation",
                                            "n_positive", "n_ambiguous", "n_negative"])
        summary_csv = os.path.join(output_dir, f"{name}_separation_summary.csv")
        summary_df.to_csv(summary_csv, index=False)
        print(f"-> {out_csv}\n-> {summary_csv}")
        return empty_calls, summary_df

    image = tifffile.imread(image_path)
    if image.ndim != 3:
        raise ValueError(f"Expected a (channel, y, x) image, got shape {image.shape}")
    dapi_channel, channels, compartment_by_channel = resolve_channels_and_compartment_from_n_channels(
        image.shape[0], channels, compartment, dapi_channel, autofluor_channel
    )
    stat_by_channel = resolve_stat_by_channel(stat, channels)
    label_mask = tifffile.imread(label_mask_path) if label_mask_path else None
    pixel_size_um = preprocess.get_pixel_size_um(image_path)

    df["_x_px"] = df["Centroid_X_um"] / pixel_size_um
    df["_y_px"] = df["Centroid_Y_um"] / pixel_size_um

    rbc_model = pooled_rbc_model
    if rbc_model is None and "Max_Crosschannel_Pixel_Corr" in df.columns:
        rbc_model = fit_pooled_rbc_model([csv_path], dapi_channel)
    n_before_rbc = len(df)
    df, n_rbc_dropped = drop_rbc_cells(df, rbc_model, drop=rbc_drop)
    if n_rbc_dropped:
        print(f"{name}: dropped {n_rbc_dropped}/{n_before_rbc} cells called 'rbc' or 'rbc_neighborhood' "
              f"(red-blood-cell/debris contamination) -- excluded from positivity calling, "
              f"overlays, and CSV output entirely")

    if autofluor_channel is not None:
        # The autofluorescence channel's own burden calc isn't tied to any one
        # target channel's compartment choice -- use the first channel's.
        af_compartment = next(iter(compartment_by_channel.values()))
        burden, flag, burden_thresh = compute_granule_burden(
            df, autofluor_channel, af_compartment, granule_flag_percentile
        )
        df["granule_burden"] = burden
        df["high_granule_burden"] = flag
        print(f"Autofluorescence channel {autofluor_channel}: flagged {flag.sum()}/{len(df)} cells "
              f"with high granule burden (top {int((1-granule_flag_percentile)*100)}%, "
              f"burden > {burden_thresh:.2f}) -- see 'high_granule_burden' column")
    elif "Granule_Area_Blob" in df.columns and df["Granule_Area_Blob"].sum() > 0:
        # No dedicated autofluorescence channel -- fall back to solid debris
        # blobs cell_analysis.py found by shape in a single channel (see
        # segment_granule_blobs()), preferred over the DAPI-debris proxy below
        # since it's detected directly rather than as a segmentation side effect.
        burden, flag, burden_thresh = compute_granule_burden_from_area_column(
            df, "Granule_Area_Blob", granule_flag_percentile
        )
        df["granule_burden"] = burden
        df["high_granule_burden"] = flag
        print(f"No --autofluor_channel given -- using detected debris blobs as a granule burden proxy: "
              f"flagged {flag.sum()}/{len(df)} cells "
              f"(top {int((1-granule_flag_percentile)*100)}%, burden > {burden_thresh:.3f}) -- "
              f"see 'high_granule_burden' column")
    elif "Granule_Area" in df.columns and df["Granule_Area"].sum() > 0:
        # Last resort: the small DAPI-channel objects cell_analysis.py dropped
        # during segmentation (see filter_small_objects()) as a granule/debris
        # burden proxy.
        burden, flag, burden_thresh = compute_granule_burden_from_area_column(
            df, "Granule_Area", granule_flag_percentile
        )
        df["granule_burden"] = burden
        df["high_granule_burden"] = flag
        print(f"No --autofluor_channel given -- using dropped small-DAPI-object debris as a granule "
              f"burden proxy instead: flagged {flag.sum()}/{len(df)} cells "
              f"(top {int((1-granule_flag_percentile)*100)}%, burden > {burden_thresh:.3f}) -- "
              f"see 'high_granule_burden' column")

    if granule_drop_threshold is not None and "granule_burden" in df.columns:
        n_before = len(df)
        df = df[df["granule_burden"] <= granule_drop_threshold].reset_index(drop=True)
        n_dropped = n_before - len(df)
        if n_dropped:
            print(f"Dropped {n_dropped}/{n_before} cells with granule_burden > {granule_drop_threshold} "
                  f"-- excluded from positivity calling, overlays, and CSV output entirely")

    summary_rows = []
    for ch in channels:
        ch_compartment = compartment_by_channel[ch]
        ch_stat = stat_by_channel[ch]
        pre_fit_gmm = pooled_gmms.get(ch) if pooled_gmms else None

        if pre_fit_gmm is None:
            # No pooled model for this channel (standalone call_and_plot_positivity.py
            # usage, or an autofluor-channel run where pooling is skipped entirely --
            # see run_full_pipeline.py) -- decide per-image whether this channel's
            # own separation is weak enough to fall back to Dot_Density. image/label_mask
            # are already loaded above, so the on-the-fly computation (if triggered)
            # costs nothing extra to set up.
            def _single_image_on_demand(channel, _image=image, _label_mask=label_mask,
                                         _pixel_size_um=pixel_size_um, _df=df, _csv_path=csv_path):
                if _label_mask is None:
                    return None
                label_ids = _df["Cell_ID"].values.astype(int)
                dot_count, dot_density = cell_analysis.compute_dot_density_for_image(
                    _image, _label_mask, label_ids, _df["Cell: Area"].values, channel,
                    granule_blob_channel=granule_blob_channel, pixel_size_um=_pixel_size_um,
                )
                # Also cache back into the ORIGINAL *_cells.csv (not _df, which is this
                # run's copy plus _x_px/_y_px/etc., AND may already have fewer rows than
                # the original file -- granule-burden dropping above removes cells from
                # _df before this ever runs. Map by Cell_ID rather than assigning
                # positionally so lengths never need to match; a cell dropped from _df
                # (excluded from this run's analysis anyway) just gets NaN here, same as
                # cell_analysis.py would leave it if it were missing a stat.
                try:
                    cached = pd.read_csv(_csv_path)
                    dc_by_id = pd.Series(dot_count, index=label_ids)
                    dd_by_id = pd.Series(dot_density, index=label_ids)
                    cached[f"Cell: Channel {channel}: Dot_Count"] = cached["Cell_ID"].map(dc_by_id)
                    cached[f"Cell: Channel {channel}: Dot_Density"] = cached["Cell_ID"].map(dd_by_id)
                    cached.to_csv(_csv_path, index=False)
                    print(f"    Computed + cached Dot_Density for channel {channel} in "
                          f"{os.path.basename(_csv_path)}")
                except Exception as e:
                    print(f"    Computed Dot_Density for channel {channel} but failed to cache it "
                          f"back to {_csv_path}: {e}")
                return dot_count, dot_density

            ch_compartment, ch_stat, pre_fit_gmm, _, _ = resolve_compartment_stat_with_dot_density_fallback(
                df, ch, ch_compartment, ch_stat, on_demand_dot_density_fn=_single_image_on_demand,
                fallback_channels=dot_fallback_channels,
            )

        print(f"\nChannel {ch} ({ch_compartment}):")
        proba_col = f"ch{ch}_positive_probability"
        call_col = f"ch{ch}_call"

        column_override = None
        if autofluor_channel is not None and ch != autofluor_channel:
            shared_af = pooled_af_params.get(ch) if pooled_af_params else None
            corrected, corrected_col, diag = correct_for_autofluorescence(
                df, ch, autofluor_channel, ch_compartment, ch_stat,
                slope=(shared_af["slope"] if shared_af else None),
                intercept=(shared_af["intercept"] if shared_af else None),
            )
            df[corrected_col] = corrected
            column_override = corrected_col
            if shared_af is None:
                pre_fit_gmm = None  # fit above was on the uncorrected column -- refit on the AF-corrected one
            # else: pre_fit_gmm already came pre-fit (see fit_pooled_gmms()) on pooled
            # values corrected with this SAME shared slope/intercept -- keep using it.
            print(f"  AF correction: {diag['af_col']} -> r={diag['r']:.2f}, slope={diag['slope']:.3f}"
                  f"  ({'meaningful relationship' if abs(diag['r']) > 0.3 else 'weak/negligible -- correction will barely change values'}"
                  f"{', pooled across the whole batch' if shared_af else ''})")

        proba_pos, call, stats = call_channel_positivity(
            df, ch, compartment=ch_compartment, stat=ch_stat,
            pos_thresh=pos_thresh, neg_thresh=neg_thresh, column_override=column_override,
            gmm=pre_fit_gmm,
        )
        df[proba_col] = proba_pos
        df[call_col] = call

        counts = pd.Series(call).value_counts()
        print(f"  Separation (GMM component separation, in log-intensity units; "
              f"roughly: >2 well-separated/bimodal, 1-2 moderate, <1 weak/overlapping): "
              f"{stats['separation']:.2f}")
        print(f"  {dict(counts)}  (threshold~{stats['threshold_raw']:.0f} on {stats['column_used']})")

        summary_rows.append({
            "channel": ch,
            "column_used": stats["column_used"],
            "separation": stats["separation"],
            "threshold_raw": stats["threshold_raw"],
            "n_positive": int(counts.get("positive", 0)),
            "n_ambiguous": int(counts.get("ambiguous", 0)),
            "n_negative": int(counts.get("negative", 0)),
            "n_total": len(df),
        })

        overlay_path = os.path.join(output_dir, f"{name}_ch{ch}_overlay.png")
        hist_path = os.path.join(output_dir, f"{name}_ch{ch}_histogram.png")

        plot_overlay(
            image, ch_index=ch - 1, df=df, call_col=call_col,
            title=f"Channel {ch} — positivity calls ({stats['column_used']})",
            out_path=overlay_path,
            label_mask=label_mask, x_col="_x_px", y_col="_y_px",
        )
        plot_histogram(
            df, col=stats["column_used"], stats=stats, call_col=call_col,
            title=f"Channel {ch} — {stats['column_used']}",
            out_path=hist_path,
        )
        print(f"  -> {overlay_path}")
        print(f"  -> {hist_path}")

    df = df.drop(columns=["_x_px", "_y_px"])
    out_csv = os.path.join(output_dir, f"{name}_calls.csv")
    df.to_csv(out_csv, index=False)
    print(f"\n-> {out_csv}")

    summary_df = pd.DataFrame(summary_rows)
    summary_csv = os.path.join(output_dir, f"{name}_separation_summary.csv")
    summary_df.to_csv(summary_csv, index=False)
    print(f"-> {summary_csv}")
    print("\nSeparation summary:")
    print(summary_df[["channel", "column_used", "separation", "n_positive", "n_ambiguous", "n_negative"]]
          .to_string(index=False))

    return df, summary_df


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True, help="Per-cell CSV (QuPath or cell_analysis.py output)")
    parser.add_argument("--image", required=True, help="Source (channel, y, x) TIFF the CSV was derived from")
    parser.add_argument("--channels", type=int, nargs="+", default=None,
                         help="Channel numbers (1-based) to call positivity for, e.g. --channels 1 2 "
                              "(default: every channel except --dapi_channel and --autofluor_channel)")
    parser.add_argument("--dapi_channel", type=int, default=None,
                         help="1-based channel number of the DAPI/nucleus channel, excluded from the "
                              "default --channels list (default: last channel of the image)")
    parser.add_argument("--compartment", nargs="+", default=["Cytoplasm"],
                         choices=["Nucleus", "Cytoplasm", "Cell"],
                         help="Which compartment's intensity to threshold on -- one value applied to "
                              "every channel, or one value per --channels entry, matched positionally "
                              "(default: Cytoplasm)")
    parser.add_argument("--stat", nargs="+", default=["Mean"],
                         choices=["Mean", "Median", "Dot_Count", "Dot_Density"],
                         help="Which statistic to threshold on -- one value applied to every channel, "
                              "or one value per --channels entry, matched positionally (default: Mean; "
                              "use Median if the channel suffers from punctate autofluorescence "
                              "contamination; use Dot_Count/Dot_Density for a genuinely punctate marker "
                              "counted via cell_analysis.py's --puncta_channel -- Dot_Density (dots / "
                              "cell area) is preferred over raw Dot_Count, which is confounded by cell "
                              "size; only computed for the Cell compartment, so pass --compartment Cell "
                              "for that channel)")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--pos_thresh", type=float, default=0.8,
                         help="Probability above which a cell is called positive (default 0.8)")
    parser.add_argument("--neg_thresh", type=float, default=0.2,
                         help="Probability below which a cell is called negative (default 0.2)")
    parser.add_argument("--autofluor_channel", type=int, default=None,
                         help="Channel number (1-based) of the autofluorescence channel, if present. "
                              "When given, target channels are linearly corrected against it before "
                              "thresholding, and cells with punctate/spiky autofluorescence are flagged.")
    parser.add_argument("--granule_flag_percentile", type=float, default=0.9,
                         help="Percentile of autofluorescence 'burden' above which a cell is flagged "
                              "as granule-heavy (default 0.9, i.e. top 10%%)")
    parser.add_argument("--granule_drop_threshold", type=float, default=0.5,
                         help="Cells with granule_burden above this are dropped entirely (excluded from "
                              "calling, overlays, and CSV output), not just flagged. Only a literal area "
                              "fraction (0-1) with the --autofluor_channel-free debris-mask fallback; "
                              "with --autofluor_channel it's a Std.Dev./Median ratio instead (default 0.5)")
    parser.add_argument("--no_granule_drop", action="store_true",
                         help="Disable automatic dropping -- still compute and flag granule_burden/"
                              "high_granule_burden, just don't remove any cells")
    parser.add_argument("--label_mask", default=None,
                         help="Path to a label-ID TIFF (the *_cell_labels.tif saved by cell_analysis.py) "
                              "where each cell's pixels equal its Cell_ID. If given, overlay PNGs fill "
                              "each cell's actual segmented footprint with its call color instead of "
                              "drawing an open circle at its centroid. Also required for the automatic "
                              "Dot_Density fallback (see resolve_compartment_stat_with_dot_density_fallback) "
                              "to compute Dot_Density on the fly for a weakly-separated channel.")
    parser.add_argument("--granule_blob_channel", type=int, default=None,
                         help="Pass the SAME value given to cell_analysis.py's --granule_blob_channel at "
                              "Stage 1, if any -- only affects the automatic Dot_Density fallback: "
                              "recomputes the same debris mask fresh from the image (deterministic, no "
                              "segmentation needed) so on-the-fly Dot_Density excludes the same pixels")
    parser.add_argument("--no_rbc_drop", action="store_true",
                         help="Disable automatic red-blood-cell/debris exclusion (on by default -- see "
                              "compute_rbc_burden()). Fits a model fresh on this one CSV's own cells "
                              "(no pooling across positions in this single-image CLI) -- still computes "
                              "and keeps 'rbc_call'/'rbc_probability' columns for review either way.")
    parser.add_argument("--dot_fallback_channels", type=int, nargs="*",
                         default=list(DEFAULT_DOT_FALLBACK_CHANNELS),
                         help="Punctate channels (default: 3, DLL3) that are always called on Cell: "
                              "Dot_Density instead of their --compartment/--stat split. Pass with no "
                              "values to disable Dot_Density entirely.")
    args = parser.parse_args()

    run(args.csv, args.image, args.compartment, args.stat,
        args.output_dir, args.pos_thresh, args.neg_thresh,
        channels=args.channels, dapi_channel=args.dapi_channel,
        autofluor_channel=args.autofluor_channel,
        granule_flag_percentile=args.granule_flag_percentile,
        granule_drop_threshold=(None if args.no_granule_drop else args.granule_drop_threshold),
        label_mask_path=args.label_mask, granule_blob_channel=args.granule_blob_channel,
        rbc_drop=(not args.no_rbc_drop), dot_fallback_channels=tuple(args.dot_fallback_channels))


if __name__ == "__main__":
    main()
