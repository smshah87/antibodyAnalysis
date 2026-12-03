"""
Per-tumor staining-quality check.

Computes a few technical staining metrics from a tumor's *_cells.csv files
(segmentation output, before positivity calling) and flags metrics that fall
outside the normal range:

  chK_nuc_cyto_p90   For each nuclear-stain channel K: 90th percentile, over
                     cells, of nuclear mean / cytoplasmic mean. A good nuclear
                     stain shows clear nuclear enrichment at least in its
                     brightest cells. The 90th percentile (not the median)
                     works both for stains in every nucleus (H4AC) and for
                     markers in only a subset (Olig2/Sox9). Low = bad.
  dapi_nuc_cyto      Median DAPI nuclear / cytoplasmic mean. Low = bad.
  crosschannel_corr  Median Max_Crosschannel_Pixel_Corr. Independent stains
                     shouldn't paint the same pixels; high values mean a
                     shared non-specific signal (autofluorescence, background,
                     bleed-through). High = bad.
  chK_field_sd       For each channel K expected to stain every nucleus
                     (H4AC, and DAPI): SD across fields of log(median nuclear
                     mean). Patchy or uneven staining makes whole fields
                     brighter or dimmer. High = bad. Not used for subset
                     markers, whose field-to-field variation can be biology.

Cells with nuclear DAPI < 25% of the tumor median (RBC ghosts/debris) are
ignored, and fields with < 30 cells are skipped for the field metric.

Each metric is turned into a robust z-score in its "bad" direction,
(x - median) / (1.4826 * MAD), against a reference distribution:
  - by default REFERENCE below, computed from the 15-tumor DLL3/H4AC batch
    (Nov 2026), so a single tumor can be checked on its own;
  - or, in batch mode (several --input_dirs), from the tumors given.
z >= QC_WARN_Z -> 'warn', z >= QC_FLAG_Z -> 'flag'. A tumor's overall status is
its worst metric. On the reference batch this flags 3459 (patchy H4AC across
fields, z=4.1), 1836 (uneven DAPI across fields z=3.1, cross-channel
correlation z=2.3) and 2006 (cross-channel correlation, z=3.1), and warns on
3600 (H4AC field evenness) and 3591 (DAPI field evenness). 1836's H4AC
nuclear specificity is the lowest of the 15 but within the batch's wide spread
(3591 and 3796 are close), so it doesn't flag on that metric alone.

The flags are a prompt to look at the images, not an automatic exclusion
rule; excluding a tumor should be decided on the images and applied the
same way to every group.

Usage:
  python staining_qc.py --input_dirs DIR [DIR ...] [--labels L ...]
      [--nuclear_channels 1 2] [--uniform_channels 2] [--dapi_channel 4]
      [--batch_reference] [--output_csv out.csv]
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

QC_WARN_Z = 2.0
QC_FLAG_Z = 3.0
QC_MIN_DAPI_FRACTION = 0.25
QC_MIN_CELLS_PER_FIELD = 30

# metric-name pattern -> direction ("low" or "high" is bad)
_DIRECTION = {"nuc_cyto_p90": "low", "dapi_nuc_cyto": "low", "crosschannel_corr": "high", "field_sd": "high"}

# (median, MAD) per metric over the 15-tumor reference batch. Filled from
# `python staining_qc.py --input_dirs <15 dirs> --batch_reference --print_reference`.
REFERENCE = {
    "ch1_nuc_cyto_p90": (2.44, 0.5594),
    "ch2_nuc_cyto_p90": (3.855, 1.227),
    "dapi_nuc_cyto": (13.18, 1.339),
    "crosschannel_corr": (0.3021, 0.06856),
    "ch2_field_sd": (0.3349, 0.07237),
    "dapi_field_sd": (0.1465, 0.03159),
}


def _direction(metric):
    for k, v in _DIRECTION.items():
        if metric.endswith(k):
            return v
    return None


def _load_cells(input_dir, columns):
    frames = []
    for p in sorted(glob.glob(os.path.join(input_dir, "**", "*_cells.csv"), recursive=True)):
        try:
            head = pd.read_csv(p, nrows=0).columns
        except Exception:
            continue
        use = [c for c in columns if c in head]
        if not use:
            continue
        f = pd.read_csv(p, usecols=use).apply(pd.to_numeric, errors="coerce")
        f["_field"] = p
        frames.append(f)
    if not frames:
        return None
    return pd.concat(frames, ignore_index=True)


def compute_metrics(input_dir, nuclear_channels=(1, 2), uniform_channels=(2,), dapi_channel=4):
    """Returns {metric: value} for one tumor's input_dir, or {} if no cells found."""
    col = lambda comp, ch: f"{comp}: Channel {ch}: Mean"
    chans = sorted(set(nuclear_channels) | set(uniform_channels) | {dapi_channel})
    cols = [col(c, k) for k in chans for c in ("Nucleus", "Cytoplasm")] + ["Max_Crosschannel_Pixel_Corr"]
    a = _load_cells(input_dir, cols)
    dn = col("Nucleus", dapi_channel)
    if a is None or dn not in a.columns:
        return {}
    a = a[a[dn].notna()]
    a = a[a[dn] >= QC_MIN_DAPI_FRACTION * a[dn].median()]
    m = {"n_cells": int(len(a))}

    def ratio(k):
        n, c = col("Nucleus", k), col("Cytoplasm", k)
        if n not in a.columns or c not in a.columns:
            return None
        return ((a[n].clip(lower=0) + 1) / (a[c].clip(lower=0) + 1)).dropna()

    for k in nuclear_channels:
        r = ratio(k)
        if r is not None and len(r):
            m[f"ch{k}_nuc_cyto_p90"] = float(r.quantile(0.9))
    r = ratio(dapi_channel)
    if r is not None and len(r):
        m["dapi_nuc_cyto"] = float(r.median())
    if "Max_Crosschannel_Pixel_Corr" in a.columns:
        m["crosschannel_corr"] = float(a["Max_Crosschannel_Pixel_Corr"].median())
    for k in sorted(set(uniform_channels) | {dapi_channel}):
        n = col("Nucleus", k)
        if n not in a.columns:
            continue
        g = a.groupby("_field")[n]
        med = g.median()[g.size() >= QC_MIN_CELLS_PER_FIELD]
        med = med[med > 0]
        if len(med) >= 3:
            name = "dapi_field_sd" if k == dapi_channel else f"ch{k}_field_sd"
            m[name] = float(np.log(med).std())
    return m


def score(metrics, reference):
    """Adds robust z (bad direction) and a per-metric status. Returns a long DataFrame."""
    rows = []
    for k, v in metrics.items():
        d = _direction(k)
        if d is None or k not in reference:
            continue
        med, mad = reference[k]
        z = (v - med) / (1.4826 * mad) if mad > 0 else 0.0
        z = -z if d == "low" else z
        status = "flag" if z >= QC_FLAG_Z else "warn" if z >= QC_WARN_Z else "ok"
        rows.append({"metric": k, "value": v, "ref_median": med, "bad_if": d, "z": z, "status": status})
    return pd.DataFrame(rows)


def reference_from(metrics_by_label):
    df = pd.DataFrame(metrics_by_label).T
    ref = {}
    for c in df.columns:
        if _direction(c) is None:
            continue
        x = df[c].dropna().astype(float)
        if len(x) >= 3:
            ref[c] = (float(x.median()), float((x - x.median()).abs().median()))
    return ref


def summarize(label, scored):
    if scored.empty:
        return "ok", f"{label}: staining QC: no metrics with a reference range"
    worst = "flag" if (scored.status == "flag").any() else "warn" if (scored.status == "warn").any() else "ok"
    bad = scored[scored.status != "ok"].sort_values("z", ascending=False)
    detail = ", ".join(f"{r.metric}={r.value:.3g} (normal ~{r.ref_median:.3g}, z={r.z:.1f}, {r.status})"
                       for r in bad.itertuples())
    msg = f"{label}: staining QC {worst.upper()}" + (f": {detail}" if detail else "")
    return worst, msg


def run_for_tumor(input_dir, label=None, nuclear_channels=(1, 2), uniform_channels=(2,), dapi_channel=4,
                  reference=None, output_csv=None):
    """Pipeline entry point: compute, score against REFERENCE, print, and save
    <input_dir>/staining_qc.csv. Returns (status, scored DataFrame)."""
    label = label or os.path.basename(os.path.normpath(input_dir))
    reference = REFERENCE if reference is None else reference
    metrics = compute_metrics(input_dir, nuclear_channels, uniform_channels, dapi_channel)
    scored = score(metrics, reference)
    status, msg = summarize(label, scored)
    print(("WARNING: " if status != "ok" else "") + msg)
    if status != "ok":
        print("  -> look at this tumor's images before using it; flags are not an automatic exclusion.")
    if not scored.empty:
        scored.insert(0, "tumor", label)
        scored["tumor_status"] = status
        scored.to_csv(output_csv or os.path.join(input_dir, "staining_qc.csv"), index=False)
    return status, scored


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--input_dirs", nargs="+", required=True)
    p.add_argument("--labels", nargs="+", default=None)
    p.add_argument("--nuclear_channels", type=int, nargs="+", default=[1, 2],
                   help="Nuclear stains to check for nuclear specificity (default: 1 2 = lineage marker, H4AC)")
    p.add_argument("--uniform_channels", type=int, nargs="+", default=[2],
                   help="Stains expected in every nucleus, checked for field-to-field evenness (default: 2 = H4AC; "
                        "DAPI is always included)")
    p.add_argument("--dapi_channel", type=int, default=4)
    p.add_argument("--batch_reference", action="store_true",
                   help="Score against the tumors given here instead of the built-in REFERENCE")
    p.add_argument("--print_reference", action="store_true", help="Print the batch's (median, MAD) as a REFERENCE dict")
    p.add_argument("--output_csv", default=None, help="Combined long-format CSV for all tumors")
    args = p.parse_args()
    labels = args.labels or [os.path.basename(os.path.normpath(d)) for d in args.input_dirs]
    if len(labels) != len(args.input_dirs):
        p.error("--labels must match --input_dirs")

    metrics = {lab: compute_metrics(d, args.nuclear_channels, args.uniform_channels, args.dapi_channel)
               for lab, d in zip(labels, args.input_dirs)}
    ref = reference_from(metrics) if args.batch_reference or not REFERENCE else REFERENCE
    if args.print_reference:
        print("REFERENCE = {")
        for k, (m, s) in ref.items():
            print(f"    {k!r}: ({m:.4g}, {s:.4g}),")
        print("}")
    print(pd.DataFrame(metrics).T.round(3).to_string())
    out = []
    for lab in labels:
        sc = score(metrics[lab], ref)
        status, msg = summarize(lab, sc)
        print(msg)
        if not sc.empty:
            sc.insert(0, "tumor", lab)
            sc["tumor_status"] = status
            out.append(sc)
    if args.output_csv and out:
        pd.concat(out).to_csv(args.output_csv, index=False)
        print(f"-> {args.output_csv}")


if __name__ == "__main__":
    main()
