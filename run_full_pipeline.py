"""
End-to-end test/orchestration script: runs the full pipeline (preprocess ->
cell_analysis -> call_and_plot_positivity) on every raw image in a folder, and
saves ALL outputs for each image into a single subfolder named after that
image -- so everything for one image lives in one place instead of being
scattered across three separate output directories.

Expects preprocess.py, cell_analysis.py, and call_and_plot_positivity.py to be
in the same folder as this script.

Output layout:
    input_dir/
        image1_raw.tif
        image2_raw.tif
        image1_raw/                              <- created by this script
            MAX_BGSUB_image1_raw.tif              (preprocess.py output)
            MAX_BGSUB_image1_raw_cells.csv         (cell_analysis.py output)
            MAX_BGSUB_image1_raw_segmentation_overlay.png  (nucleus + cell mask QC overlay)
            MAX_BGSUB_image1_raw_cells_calls.csv   (call_and_plot_positivity.py output)
            MAX_BGSUB_image1_raw_cells_separation_summary.csv
            MAX_BGSUB_image1_raw_cells_ch1_overlay.png
            MAX_BGSUB_image1_raw_cells_ch1_histogram.png
            ...
        image2_raw/
            ...

Pixel size (microns/pixel) is never a user-supplied argument -- every stage
reads it back automatically from the image it's given (see
preprocess.get_pixel_size_um()). Any number of channels is supported, and
--channels defaults to every channel except --dapi_channel and
--autofluor_channel (the usual case: every marker channel gets called).

Segmentation is skipped and its existing output reused automatically for any
image whose *_cells.csv and *_cell_labels.tif are already in its output
folder -- only images without those get (re-)segmented. Pass --resegment to
force a fresh segmentation run for every image regardless (needed after
changing a segmentation-affecting option like --cell_expansion_px or
--segmentation_method).

Runs in three stages, not one pass per image: (1) preprocess + segment every
image, (2) fit ONE positivity-calling model per channel on cells POOLED
across every position in the batch, (3) call positivity + save QC overlays
per image using that shared model. Positivity calling always reruns (no
caching there), so re-running this after only segmentation was cached picks
up right where it left off and redoes calling for everyone with the current
pooled model. Stage 2 exists because a 2-component GMM fit independently on
just one position's own cells assumes that position has enough of its own
cells to reveal a real positive/negative split -- for a sparse marker, many
individual fields of view won't, and an independent per-position fit in that
case just carves an arbitrary split out of what's actually a unimodal
population (near-zero separation, most cells "ambiguous"). Pooling across
the whole batch borrows statistical power from positions where the marker
happens to be more common. See call_and_plot_positivity.fit_pooled_gmms().

Usage:
    python run_full_pipeline.py --input_dir raw/

    # with autofluorescence correction (only if that image actually has an
    # autofluorescence channel -- see call_and_plot_positivity.py docstring)
    python run_full_pipeline.py --input_dir raw/ --autofluor_channel 3

    # force every image to be re-segmented (e.g. after changing --cell_expansion_px)
    python run_full_pipeline.py --input_dir raw/ --resegment --cell_expansion_px 15

    # process 4 images at a time in parallel (each image's segmentation is
    # independent of the others, so this can speed up a large batch on a
    # multi-core machine)
    python run_full_pipeline.py --input_dir raw/ --workers 4

    # read raw files from one location but write every output subfolder to a
    # different one (e.g. raw on a scratch drive, outputs on the shared
    # drive) -- combine with --keep_raw to also leave the raw files
    # untouched in --input_dir instead of deleting them after preprocessing
    python run_full_pipeline.py --input_dir D:/raw/tumor1 --output_dir "E:/histone project/tumor1" --keep_raw
"""

import argparse
import concurrent.futures
import glob
import os
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import preprocess
import cell_analysis
import call_and_plot_positivity as positivity


def _limit_threads(n_threads):
    """
    ProcessPoolExecutor initializer: caps how many CPU threads this worker
    process's numeric libraries (TensorFlow/StarDist, PyTorch/Cellpose, numpy's
    BLAS backend) are allowed to use. Without this, every worker tries to grab
    every core for its own single-image inference, so running --workers>1 of
    them at once causes CPU oversubscription instead of a speedup. Must run
    before those libraries are imported, which is why this is the pool
    initializer rather than something called from inside segment_one_image --
    cell_analysis.py only imports tensorflow/torch lazily (inside
    segment_nuclei_stardist()/segment_nuclei_cellpose()), so setting these
    env vars as soon as the worker process starts is early enough.
    """
    n_threads = str(max(1, n_threads))
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "TF_NUM_INTEROP_THREADS", "TF_NUM_INTRAOP_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = n_threads


def _segment_one_image_worker(raw_tif_path, args):
    """Runs in a worker process; exceptions can't cross the process boundary
    as-is, so they're caught and returned as a plain string instead."""
    try:
        result = segment_one_image(raw_tif_path, args)
        return raw_tif_path, True, result
    except Exception:
        return raw_tif_path, False, traceback.format_exc()


def segment_one_image(raw_tif_path, args):
    """
    Preprocessing + segmentation only. Positivity calling is a separate,
    later stage (see call_positivity_one_image()) run only after EVERY
    image in the batch has been segmented, so a positivity-calling model can
    be fit on cells pooled across the whole batch first -- see
    call_and_plot_positivity.fit_pooled_gmms() for why that matters.

    Returns (cells_csv_path, label_mask_path, preprocessed_path).
    """
    name = os.path.splitext(os.path.basename(raw_tif_path))[0]
    output_root = args.output_dir if args.output_dir else os.path.dirname(raw_tif_path)
    out_folder = os.path.join(output_root, name)
    os.makedirs(out_folder, exist_ok=True)
    print(f"\n{'=' * 70}\n{name}\n{'=' * 70}")

    print("[1/2] Preprocessing (max projection + background subtraction)...")
    preprocessed_path = preprocess.process_one_image(
        raw_tif_path, out_folder,
        rolling_ball_radius=args.rolling_ball_radius,
        keep_raw=args.keep_raw,
    )

    processed_name = os.path.splitext(os.path.basename(preprocessed_path))[0]
    cells_csv_path = os.path.join(out_folder, f"{processed_name}_cells.csv")
    label_mask_path = os.path.join(out_folder, f"{processed_name}_cell_labels.tif")

    if not args.resegment and os.path.exists(cells_csv_path) and os.path.exists(label_mask_path):
        print(f"\n[2/2] Cell segmentation + measurement... SKIPPED -- reusing existing "
              f"{os.path.basename(cells_csv_path)} and {os.path.basename(label_mask_path)} "
              f"(pass --resegment to force a fresh run)")
    else:
        print("\n[2/2] Cell segmentation + measurement...")
        cells_csv_path, label_mask_path = cell_analysis.process_one_image(
            preprocessed_path, out_folder,
            cell_expansion_px=args.cell_expansion_px,
            use_gpu=(False if args.cpu else None),
            diameter=args.diameter,
            segmentation_method=args.segmentation_method,
            stardist_prob_thresh=args.stardist_prob_thresh,
            stardist_nms_thresh=args.stardist_nms_thresh,
            dapi_channel=args.dapi_channel,
            min_nucleus_area_um2=args.min_nucleus_area_um2,
            granule_blob_channel=args.granule_blob_channel,
            granule_blob_min_diameter_um=args.granule_blob_min_diameter_um,
            granule_blob_max_eccentricity=args.granule_blob_max_eccentricity,
            granule_blob_min_solidity=args.granule_blob_min_solidity,
            granule_blob_min_intensity_ratio=args.granule_blob_min_intensity_ratio,
            granule_blob_mask_expansion_px=args.granule_blob_mask_expansion_px,
            extra_rolling_ball_channel=args.extra_rolling_ball_channel,
            extra_rolling_ball_radius=args.extra_rolling_ball_radius,
            puncta_channel=args.puncta_channel,
            puncta_min_diameter_um=args.puncta_min_diameter_um,
            puncta_max_diameter_um=args.puncta_max_diameter_um,
            puncta_log_threshold_rel=args.puncta_log_threshold_rel,
        )

    return cells_csv_path, label_mask_path, preprocessed_path


def _call_positivity_one_worker(cells_csv_path, label_mask_path, preprocessed_path, args,
                                 pooled_gmms, channels, compartment_by_channel, stat_by_channel,
                                 pooled_af_params=None, pooled_rbc_model=None):
    try:
        out_folder = call_positivity_one_image(
            cells_csv_path, label_mask_path, preprocessed_path, args,
            pooled_gmms, channels, compartment_by_channel, stat_by_channel,
            pooled_af_params=pooled_af_params, pooled_rbc_model=pooled_rbc_model,
        )
        return cells_csv_path, True, out_folder
    except Exception:
        return cells_csv_path, False, traceback.format_exc()


def call_positivity_one_image(cells_csv_path, label_mask_path, preprocessed_path, args,
                               pooled_gmms, channels, compartment_by_channel, stat_by_channel,
                               pooled_af_params=None, pooled_rbc_model=None):
    out_folder = os.path.dirname(cells_csv_path)
    name = os.path.splitext(os.path.basename(preprocessed_path))[0]
    print(f"\n--- Positivity calling + QC overlays: {name} ---")
    positivity.run(
        csv_path=cells_csv_path,
        image_path=preprocessed_path,
        label_mask_path=label_mask_path,
        channels=channels,
        dapi_channel=args.dapi_channel,
        compartment=[compartment_by_channel[ch] for ch in channels],
        stat=[stat_by_channel[ch] for ch in channels],
        output_dir=out_folder,
        pos_thresh=args.pos_thresh,
        neg_thresh=args.neg_thresh,
        autofluor_channel=args.autofluor_channel,
        granule_flag_percentile=args.granule_flag_percentile,
        granule_drop_threshold=(None if args.no_granule_drop else args.granule_drop_threshold),
        pooled_gmms=pooled_gmms,
        pooled_af_params=pooled_af_params,
        pooled_rbc_model=pooled_rbc_model,
        rbc_drop=(not args.no_rbc_drop),
        granule_blob_channel=args.granule_blob_channel,
        dot_fallback_channels=tuple(args.dot_fallback_channels),
    )
    print(f"-> All outputs for {name} saved in: {out_folder}")
    return out_folder


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input_dir", required=True, help="Folder of raw MMStack TIFF files")
    parser.add_argument("--output_dir", default=None,
                         help="Folder to write every image's per-image output subfolder into, "
                              "instead of alongside the raw file in --input_dir. Useful to keep raw "
                              "files on one drive/location while outputs land on another -- combine "
                              "with --keep_raw if the raw files should also be left untouched in "
                              "--input_dir. Default: same as --input_dir (original behavior).")
    parser.add_argument("--pattern", default="*.tif", help="Glob pattern for raw input files")
    parser.add_argument("--channels", type=int, nargs="+", default=None,
                         help="Channel numbers (1-based) to call positivity for, e.g. --channels 1 2 "
                              "(default: every channel except --dapi_channel and --autofluor_channel)")

    # preprocess.py options
    parser.add_argument("--rolling_ball_radius", type=int, default=50)
    parser.add_argument("--keep_raw", action="store_true",
                         help="Keep each raw file after its preprocessed MAX_BGSUB_*.tif has been saved. "
                              "By default (this flag off), raw files are DELETED once preprocessed, "
                              "since nothing downstream (segmentation, positivity calling) ever reads "
                              "the raw file again. Safe to delete across repeated runs on the same "
                              "folder: if a raw file is already deleted, its existing preprocessed "
                              "output is reused instead of failing. Pass this flag if you still need the "
                              "raw files (e.g. archiving them elsewhere, or still tuning "
                              "--rolling_ball_radius, which can only be re-tuned from the raw file).")

    # cell_analysis.py options
    parser.add_argument("--cell_expansion_px", type=float, default=cell_analysis.CELL_EXPANSION_PX,
                         help="Cytoplasm ring width in pixels (default %(default)s)")
    parser.add_argument("--diameter", type=float, default=None,
                         help="Expected nucleus diameter in pixels (Cellpose only; recommended once "
                              "known; auto-estimation is slower/less consistent)")
    parser.add_argument("--cpu", action="store_true", help="Force CPU for segmentation")
    parser.add_argument("--segmentation_method", default="cellpose", choices=["cellpose", "stardist"],
                         help="Nucleus segmentation backend (default: cellpose)")
    parser.add_argument("--stardist_prob_thresh", type=float, default=None,
                         help="StarDist detection probability threshold (None = model default)")
    parser.add_argument("--stardist_nms_thresh", type=float, default=None,
                         help="StarDist non-max-suppression threshold (None = model default)")
    parser.add_argument("--dapi_channel", type=int, default=cell_analysis.DAPI_CHANNEL,
                         help="1-based channel number of the DAPI/nucleus channel in the preprocessed "
                              "stack (same convention as --channels; default: last channel of the "
                              "image, since DAPI is almost always acquired last)")
    parser.add_argument("--min_nucleus_area_um2", type=float, default=cell_analysis.MIN_NUCLEUS_AREA_UM2,
                         help="Detected objects smaller than this (in um^2) are dropped as granules/"
                              "debris rather than real nuclei (default %(default)s; set to 0 to disable)")
    parser.add_argument("--granule_blob_channel", type=int, default=None,
                         help="1-based channel number to detect solid debris blobs in, distinguishing "
                              "them from real punctate/grainy signal by shape alone (see "
                              "cell_analysis.segment_granule_blobs()) -- default: none, disabled. "
                              "Flagged pixels are excluded from every channel's intensity stats, saved "
                              "as *_granule_overlay.png")
    parser.add_argument("--granule_blob_min_diameter_um", type=float,
                         default=cell_analysis.GRANULE_BLOB_MIN_DIAMETER_UM,
                         help="Minimum equivalent-circular-diameter (in um) for an object in "
                              "--granule_blob_channel to count as a debris blob rather than real punctate "
                              "signal (default %(default)s)")
    parser.add_argument("--granule_blob_max_eccentricity", type=float,
                         default=cell_analysis.GRANULE_BLOB_MAX_ECCENTRICITY,
                         help="Maximum eccentricity (0=circle, 1=a line) for a debris blob (default %(default)s)")
    parser.add_argument("--granule_blob_min_solidity", type=float,
                         default=cell_analysis.GRANULE_BLOB_MIN_SOLIDITY,
                         help="Minimum solidity (area/convex_area) for a debris blob -- real punctate "
                              "signal breaks into many small, low-solidity components at this threshold, "
                              "while genuine debris stays one solid, filled-in region (default %(default)s)")
    parser.add_argument("--granule_blob_min_intensity_ratio", type=float,
                         default=cell_analysis.GRANULE_BLOB_MIN_INTENSITY_RATIO,
                         help="An object's own mean intensity must be at least this many times the "
                              "channel's Otsu threshold to count as a debris blob -- 1.0 (default) is the "
                              "validated setting (no extra requirement beyond clearing Otsu); shape does the "
                              "real discriminating here and raising this rarely helps, see "
                              "cell_analysis.segment_granule_blobs() (default %(default)s)")
    parser.add_argument("--granule_blob_mask_expansion_px", type=float,
                         default=cell_analysis.GRANULE_BLOB_MASK_EXPANSION_PX,
                         help="After shape/intensity filtering, dilate the kept debris blob mask outward "
                              "by this many pixels -- debris typically has a dim halo of partially-"
                              "thresholded pixels right at its edge that clearing Otsu alone doesn't catch. "
                              "0 disables expansion (default %(default)s)")
    parser.add_argument("--extra_rolling_ball_channel", type=int, default=None,
                         help="1-based channel number to run a second, small-radius rolling-ball pass on, "
                              "for finer local background flattening than preprocess.py's main "
                              "--rolling_ball_radius pass -- applied after granule blob detection above "
                              "(not in preprocess.py), since a small-radius ball erodes debris blobs too and "
                              "would suppress the signal segment_granule_blobs() needs to see. None (default) "
                              "disables this.")
    parser.add_argument("--extra_rolling_ball_radius", type=int, default=3,
                         help="Rolling-ball radius (pixels) for the second pass, applied only to "
                              "--extra_rolling_ball_channel (default %(default)s)")
    parser.add_argument("--puncta_channel", type=int, default=None,
                         help="1-based channel number to count small, bright, punctate real signal in "
                              "(see cell_analysis.detect_puncta_blobs()) -- default: none, disabled. For "
                              "a genuinely granular/punctate marker (e.g. DLL3), a per-cell dot count can "
                              "separate positive/negative cells better than Mean/Median intensity. Adds a "
                              "Dot_Count column per compartment, plus a Dot_Density column (dots / cell "
                              "area, preferred over raw Dot_Count -- see cell_analysis.py) for the Cell "
                              "compartment only, alongside the existing intensity stats.")
    parser.add_argument("--puncta_min_diameter_um", type=float,
                         default=cell_analysis.PUNCTA_MIN_DIAMETER_UM,
                         help="Minimum expected diameter (in um) of a real punctum in --puncta_channel "
                              "-- sets the lower end of the LoG blob-detection scale search range "
                              "(default %(default)s)")
    parser.add_argument("--puncta_max_diameter_um", type=float,
                         default=cell_analysis.PUNCTA_MAX_DIAMETER_UM,
                         help="Maximum expected diameter (in um) of a real punctum in --puncta_channel "
                              "rather than a debris blob -- sets the upper end of the LoG blob-detection "
                              "scale search range (default %(default)s)")
    parser.add_argument("--puncta_log_threshold_rel", type=float,
                         default=cell_analysis.PUNCTA_LOG_THRESHOLD_REL,
                         help="LoG blob-detection response threshold, relative to the image's strongest "
                              "response -- the main sensitivity knob for --puncta_channel; lower catches "
                              "more (dimmer) puncta (default %(default)s)")
    parser.add_argument("--resegment", action="store_true",
                         help="Force segmentation (the slow step) to re-run even if an image's "
                              "*_cells.csv and *_cell_labels.tif already exist in the output folder. "
                              "By default, existing segmentation results are reused automatically and "
                              "only images without them get segmented -- pass this after changing "
                              "--cell_expansion_px, --segmentation_method, --min_nucleus_area_um2, "
                              "--granule_blob_channel, --dapi_channel, --diameter, "
                              "--extra_rolling_ball_channel/--extra_rolling_ball_radius, or "
                              "--puncta_channel and its related flags, since those change "
                              "segmentation (or the preprocessed pixels segmentation runs on) but won't "
                              "otherwise trigger a re-run.")

    # call_and_plot_positivity.py options
    parser.add_argument("--compartment", nargs="+", default=["Cytoplasm"],
                         choices=["Nucleus", "Cytoplasm", "Cell"],
                         help="One value applied to every channel, or one value per --channels entry, "
                              "matched positionally (default: Cytoplasm)")
    parser.add_argument("--stat", nargs="+", default=["Mean"],
                         choices=["Mean", "Median", "Dot_Count", "Dot_Density"],
                         help="One value applied to every channel, or one value per --channels entry, "
                              "matched positionally -- use Dot_Count/Dot_Density for a channel counted "
                              "via --puncta_channel (Dot_Density preferred -- see cell_analysis.py; both "
                              "only computed for the Cell compartment, so pass --compartment Cell for "
                              "that channel) (default: Mean)")
    parser.add_argument("--pos_thresh", type=float, default=0.8)
    parser.add_argument("--neg_thresh", type=float, default=0.2)
    parser.add_argument("--autofluor_channel", type=int, default=None,
                         help="Only set this if the image genuinely has a dedicated "
                              "autofluorescence channel -- don't point it at DAPI")
    parser.add_argument("--granule_flag_percentile", type=float, default=0.9)
    parser.add_argument("--granule_drop_threshold", type=float, default=0.5,
                         help="Cells with granule_burden above this are dropped entirely (excluded from "
                              "calling, overlays, and CSV output), not just flagged. Only a literal area "
                              "fraction (0-1) with the --autofluor_channel-free debris-mask fallback; "
                              "with --autofluor_channel it's a Std.Dev./Median ratio instead (default 0.5)")
    parser.add_argument("--no_granule_drop", action="store_true",
                         help="Disable automatic dropping -- still compute and flag granule_burden/"
                              "high_granule_burden, just don't remove any cells")
    parser.add_argument("--no_rbc_drop", action="store_true",
                         help="Disable automatic red-blood-cell/debris exclusion (on by default -- see "
                              "call_and_plot_positivity.compute_rbc_burden()). Still computes and keeps "
                              "'rbc_call'/'rbc_probability' columns for review, just doesn't remove any "
                              "cells, including from the pooled marker-channel GMM fits")
    parser.add_argument("--dot_fallback_channels", type=int, nargs="*",
                         default=list(positivity.DEFAULT_DOT_FALLBACK_CHANNELS),
                         help="Punctate channels (default: 3, DLL3) that are always called on Cell: "
                              "Dot_Density instead of their --compartment/--stat split. Any other channel "
                              "keeps its own split (with a warning if it separates weakly). Pass with no "
                              "values to disable Dot_Density entirely.")
    parser.add_argument("--qc_nuclear_channels", type=int, nargs="*", default=[1, 2],
                         help="Nuclear stains checked for nuclear specificity by the end-of-run staining QC "
                              "(see staining_qc.py; default: 1 2 = lineage marker, H4AC)")
    parser.add_argument("--qc_uniform_channels", type=int, nargs="*", default=[2],
                         help="Stains expected in every nucleus, checked for field-to-field evenness by the "
                              "staining QC (default: 2 = H4AC; DAPI is always checked)")
    parser.add_argument("--no_staining_qc", action="store_true",
                         help="Skip the end-of-run per-tumor staining QC (writes staining_qc.csv and warns "
                              "if this tumor's staining looks technically poor)")

    # parallelism options
    parser.add_argument("--workers", type=int, default=1,
                         help="Number of images to process in parallel (default: 1, sequential). Each "
                              "image is independent, so this can speed up a large batch on a multi-core "
                              "machine -- but Cellpose/StarDist otherwise try to use every core for a "
                              "single image, so with --workers>1 each worker's thread count is capped "
                              "automatically (see --threads_per_worker) to avoid CPU oversubscription.")
    parser.add_argument("--threads_per_worker", type=int, default=None,
                         help="CPU threads each worker process may use (default: cpu_count // --workers, "
                              "floor 1). Only relevant when --workers > 1; tune this down if workers are "
                              "still competing for CPU, or up if --workers is small relative to core count.")
    parser.add_argument("--max_tasks_per_worker", type=int, default=25,
                         help="Recycle (kill and respawn) each worker process after it has handled this "
                              "many images, instead of reusing the same worker process for the entire "
                              "batch. Segmentation and QC-overlay plotting (matplotlib/Cellpose/PyTorch) "
                              "hold onto some memory per image that isn't fully released, so a long-lived "
                              "worker's memory footprint creeps up over hundreds of images and can "
                              "eventually fail with an out-of-memory error mid-batch -- periodic recycling "
                              "bounds that growth. Lower this if --workers * memory-per-worker is still too "
                              "much for this machine; only relevant when --workers > 1 (default %(default)s)")

    args = parser.parse_args()

    output_root = args.output_dir if args.output_dir else args.input_dir
    os.makedirs(output_root, exist_ok=True)

    raw_files = sorted(glob.glob(os.path.join(args.input_dir, args.pattern)))

    # Recover images whose raw file was already deleted by an earlier run (see
    # preprocess.py's keep_raw default) but whose preprocessed output already
    # exists. Without this, such an image is invisible to the glob above and
    # silently excluded from this run's Stage 1 entirely -- meaning it never
    # reaches Stage 2 (pooled GMM fitting) or Stage 3 (positivity calling)
    # here, even though it's already fully segmented. This matters most after
    # a run gets interrupted and resumed: everything completed before the
    # interruption would otherwise contribute nothing to this run's pooled
    # positivity-calling model or get called at all. The raw path is
    # synthesized (it doesn't need to exist) so the image flows through the
    # normal Stage 1 cache-skip path -- preprocess.process_one_image()'s own
    # missing-raw fallback reuses the existing output instead of failing.
    known_names = {os.path.splitext(os.path.basename(p))[0] for p in raw_files}
    recovered = []
    for entry in sorted(os.scandir(output_root), key=lambda e: e.name):
        if not entry.is_dir() or entry.name in known_names:
            continue
        cells_csv = os.path.join(entry.path, f"MAX_BGSUB_{entry.name}_cells.csv")
        label_mask = os.path.join(entry.path, f"MAX_BGSUB_{entry.name}_cell_labels.tif")
        if os.path.exists(cells_csv) and os.path.exists(label_mask):
            recovered.append(os.path.join(args.input_dir, f"{entry.name}.tif"))
    if recovered:
        print(f"Recovered {len(recovered)} already-segmented image(s) whose raw file was deleted by "
              f"an earlier run -- including them so they're part of this run's pooled positivity calling.")
        raw_files = sorted(raw_files + recovered)

    if not raw_files:
        print(f"No files matching {args.pattern} found in {args.input_dir}")
        return

    print(f"Found {len(raw_files)} image(s) to process.")
    n_threads = args.threads_per_worker or max(1, (os.cpu_count() or args.workers) // args.workers)
    # Set in this process's environment too, so every spawned worker inherits it at
    # startup -- _limit_threads() runs only after the worker has already imported
    # numpy (unpickling this module), too late for OpenBLAS, which otherwise commits
    # ~120 MB per logical core (~5 GB per worker on a 40-thread machine) at import.
    _limit_threads(n_threads)

    # --- Stage 1/3: preprocess + segment every image (parallelizable, cached per image) ---
    seg_results = {}  # raw_tif_path -> (cells_csv_path, label_mask_path, preprocessed_path)
    seg_succeeded, seg_failed = [], []

    # Always go through ProcessPoolExecutor, even for --workers 1 (the default) --
    # a single still-recycled worker process, not this main process running the
    # loop in-process. Segmentation (Cellpose/StarDist/PyTorch) and matplotlib
    # overlay plotting hold onto some memory per image that isn't fully released,
    # so without recycling, a large batch in one long-lived process can
    # eventually fail an allocation outright (seen in practice on a ~650-image
    # single-worker run) well before it'd run out of memory from live data alone.
    # max_tasks_per_child bounds that growth regardless of worker count.
    print(f"Segmenting with {args.workers} worker(s) ({n_threads} threads each, "
          f"recycled every {args.max_tasks_per_worker} images)...")
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=args.workers, initializer=_limit_threads, initargs=(n_threads,),
        max_tasks_per_child=args.max_tasks_per_worker,
    ) as pool:
        futures = [pool.submit(_segment_one_image_worker, p, args) for p in raw_files]
        for future in concurrent.futures.as_completed(futures):
            raw_tif_path, ok, result = future.result()
            if ok:
                seg_results[raw_tif_path] = result
                seg_succeeded.append(raw_tif_path)
            else:
                print(f"\n  FAILED (segmentation) on {raw_tif_path}: {result}")
                seg_failed.append(raw_tif_path)

    if not seg_succeeded:
        print("\nNo images segmented successfully -- nothing to call positivity on.")
        return

    # --- Stage 2/3: fit one positivity-calling model per channel, pooled across every
    # successfully segmented position in this batch -- see fit_pooled_gmms() for why a
    # model fit independently per position can fail badly for a sparse marker. ---
    print(f"\n{'=' * 70}\nFitting pooled positivity-calling model across "
          f"{len(seg_succeeded)} position(s)...\n{'=' * 70}")
    sample_preprocessed_path = seg_results[seg_succeeded[0]][2]
    dapi_channel, channels, compartment_by_channel = positivity.resolve_channels_and_compartment(
        sample_preprocessed_path, args.channels, args.compartment, args.dapi_channel, args.autofluor_channel
    )
    stat_by_channel = positivity.resolve_stat_by_channel(args.stat, channels)
    cells_csv_paths = [seg_results[p][0] for p in seg_succeeded]
    label_mask_paths = [seg_results[p][1] for p in seg_succeeded]
    image_paths = [seg_results[p][2] for p in seg_succeeded]
    pooled_gmms, pooled_af_params, pooled_rbc_model = positivity.fit_pooled_gmms(
        cells_csv_paths, channels, compartment_by_channel, stat_by_channel,
        label_mask_paths=label_mask_paths, image_paths=image_paths,
        granule_blob_channel=args.granule_blob_channel,
        autofluor_channel=args.autofluor_channel,
        dapi_channel=dapi_channel, rbc_drop=(not args.no_rbc_drop),
        workers=args.workers, max_tasks_per_worker=args.max_tasks_per_worker,
        dot_fallback_channels=tuple(args.dot_fallback_channels),
    )

    # --- Stage 3/3: positivity calling + QC overlays per position (parallelizable) ---
    call_succeeded, call_failed = [], []
    call_inputs = [seg_results[p] for p in seg_succeeded]

    # Same reasoning as Stage 1/3 above: always go through the (possibly
    # single-worker) recycled pool rather than looping in this process.
    print(f"\nCalling positivity with {args.workers} worker(s) "
          f"(recycled every {args.max_tasks_per_worker} images)...")
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=args.workers, initializer=_limit_threads, initargs=(n_threads,),
        max_tasks_per_child=args.max_tasks_per_worker,
    ) as pool:
        futures = [
            pool.submit(_call_positivity_one_worker, c, l, p, args, pooled_gmms, channels,
                        compartment_by_channel, stat_by_channel, pooled_af_params, pooled_rbc_model)
            for c, l, p in call_inputs
        ]
        for future in concurrent.futures.as_completed(futures):
            cells_csv_path, ok, result = future.result()
            if ok:
                call_succeeded.append(cells_csv_path)
            else:
                print(f"\n  FAILED (positivity calling) on {cells_csv_path}: {result}")
                call_failed.append(cells_csv_path)

    print(f"\n{'=' * 70}\nDone. {len(call_succeeded)}/{len(raw_files)} images fully processed "
          f"({len(seg_succeeded)}/{len(raw_files)} segmented successfully).")
    if seg_failed:
        print("Failed during segmentation:")
        for f in seg_failed:
            print(f"  - {f}")
    if call_failed:
        print("Failed during positivity calling:")
        for f in call_failed:
            print(f"  - {f}")

    if not args.no_staining_qc:
        import staining_qc
        print(f"\n{'=' * 70}\nStaining QC\n{'=' * 70}")
        try:
            staining_qc.run_for_tumor(
                output_root, label=os.path.basename(os.path.normpath(args.input_dir)),
                nuclear_channels=tuple(args.qc_nuclear_channels),
                uniform_channels=tuple(args.qc_uniform_channels),
                dapi_channel=dapi_channel if dapi_channel is not None else 4,
            )
        except Exception as e:
            print(f"  Staining QC failed (results above are unaffected): {e}")


if __name__ == "__main__":
    main()
