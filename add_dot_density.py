"""
Adds Cell: Channel N: Dot_Count / Dot_Density columns to already-processed
*_cells.csv files, without re-running Cellpose segmentation.

Why this works without --resegment: puncta counting only needs a whole-cell
label mask and the preprocessed image, both of which already exist on disk
(*_cell_labels.tif and the MAX_BGSUB_*.tif cell_analysis.py produced the
first time). Nucleus/Cytoplasm label masks aren't saved separately and would
require re-segmentation to recover -- but Dot_Density is only ever computed
for the Cell compartment anyway (see cell_analysis.py's analyze_image():
"Dot_Density... only computed for the Cell compartment"), so nothing here
is missing relative to what the full pipeline would have produced.

If --granule_blob_channel was used in the original run_full_pipeline.py call,
pass the SAME value here: segment_granule_blobs() is a deterministic function
of the image alone (no segmentation involved), so recomputing it fresh and
zeroing those pixels out of cell_labels before counting exactly reproduces
cell_analysis.py's own cell_labels_clean behavior.

Modifies each *_cells.csv IN PLACE (adds columns, keeps everything else) --
skips a file that already has the requested channel's Dot_Density column
unless --overwrite is passed.

Usage:
    python add_dot_density.py --input_dir "E:/histone project/.../1973" \
        --puncta_channel 1 3 --granule_blob_channel 3

After running, re-run Stage 3 (positivity calling) over the same folder --
e.g. run_full_pipeline.py with --resegment NOT passed (Stage 1/2 are still
skipped, cheap) so it re-pools GMMs and picks up the new Dot_Density column
through resolve_compartment_stat_with_dot_density_fallback().
"""

import argparse
import glob
import os

import numpy as np
import pandas as pd
import tifffile

import cell_analysis as ca


def process_one(cells_csv_path, puncta_channels, granule_blob_channel,
                 puncta_min_diameter_um, puncta_max_diameter_um, puncta_log_threshold_rel,
                 granule_blob_min_diameter_um, granule_blob_max_eccentricity,
                 granule_blob_min_solidity, granule_blob_min_intensity_ratio,
                 granule_blob_mask_expansion_px, overwrite):
    out_dir = os.path.dirname(cells_csv_path)
    base = os.path.basename(cells_csv_path)[:-len("_cells.csv")]
    label_mask_path = os.path.join(out_dir, f"{base}_cell_labels.tif")
    image_path = os.path.join(out_dir, f"{base}.tif")

    if not os.path.exists(label_mask_path):
        print(f"  SKIP: no {os.path.basename(label_mask_path)} found")
        return False
    if not os.path.exists(image_path):
        print(f"  SKIP: no {os.path.basename(image_path)} found")
        return False

    df = pd.read_csv(cells_csv_path)
    if len(df) == 0:
        print("  SKIP: 0 cells in this image")
        return False

    already_present = [ch for ch in puncta_channels
                        if f"Cell: Channel {ch}: Dot_Density" in df.columns]
    if already_present and not overwrite:
        print(f"  SKIP: Dot_Density already present for channel(s) {already_present} "
              f"(pass --overwrite to recompute)")
        return False

    cell_labels = tifffile.imread(label_mask_path)
    image = tifffile.imread(image_path)
    pixel_size_um = ca.preprocess.get_pixel_size_um(image_path)
    label_ids = df["Cell_ID"].values.astype(int)

    for ch in puncta_channels:
        dot_count, dot_density = ca.compute_dot_density_for_image(
            image, cell_labels, label_ids, df["Cell: Area"].values, ch,
            granule_blob_channel=granule_blob_channel, pixel_size_um=pixel_size_um,
            puncta_min_diameter_um=puncta_min_diameter_um, puncta_max_diameter_um=puncta_max_diameter_um,
            puncta_log_threshold_rel=puncta_log_threshold_rel,
            granule_blob_min_diameter_um=granule_blob_min_diameter_um,
            granule_blob_max_eccentricity=granule_blob_max_eccentricity,
            granule_blob_min_solidity=granule_blob_min_solidity,
            granule_blob_min_intensity_ratio=granule_blob_min_intensity_ratio,
            granule_blob_mask_expansion_px=granule_blob_mask_expansion_px,
        )
        prefix = f"Channel {ch}"
        df[f"Cell: {prefix}: Dot_Count"] = dot_count
        df[f"Cell: {prefix}: Dot_Density"] = dot_density
        print(f"  Channel {ch}: {int(dot_count.sum())} puncta assigned to cells "
              f"(mean Dot_Density={dot_density.mean():.4f})")

    df.to_csv(cells_csv_path, index=False)
    print(f"  -> updated {cells_csv_path}")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input_dir", required=True, help="Folder to search recursively for *_cells.csv")
    parser.add_argument("--puncta_channel", type=int, nargs="+", required=True,
                         help="1-based channel number(s) to detect puncta on and add Dot_Count/Dot_Density for")
    parser.add_argument("--granule_blob_channel", type=int, default=None,
                         help="Pass the SAME value used in the original run_full_pipeline.py run, if any -- "
                              "recomputes the granule-blob mask fresh from the image to exclude the same "
                              "debris pixels from counting (see module docstring)")
    parser.add_argument("--puncta_min_diameter_um", type=float, default=ca.PUNCTA_MIN_DIAMETER_UM)
    parser.add_argument("--puncta_max_diameter_um", type=float, default=ca.PUNCTA_MAX_DIAMETER_UM)
    parser.add_argument("--puncta_log_threshold_rel", type=float, default=ca.PUNCTA_LOG_THRESHOLD_REL)
    parser.add_argument("--granule_blob_min_diameter_um", type=float, default=ca.GRANULE_BLOB_MIN_DIAMETER_UM)
    parser.add_argument("--granule_blob_max_eccentricity", type=float, default=ca.GRANULE_BLOB_MAX_ECCENTRICITY)
    parser.add_argument("--granule_blob_min_solidity", type=float, default=ca.GRANULE_BLOB_MIN_SOLIDITY)
    parser.add_argument("--granule_blob_min_intensity_ratio", type=float,
                         default=ca.GRANULE_BLOB_MIN_INTENSITY_RATIO)
    parser.add_argument("--granule_blob_mask_expansion_px", type=float,
                         default=ca.GRANULE_BLOB_MASK_EXPANSION_PX)
    parser.add_argument("--overwrite", action="store_true",
                         help="Recompute even if Dot_Density already exists for a requested channel")
    parser.add_argument("--limit", type=int, default=None,
                         help="Only process the first N matching files (for a quick test run)")
    args = parser.parse_args()

    csv_paths = sorted(glob.glob(os.path.join(args.input_dir, "**", "*_cells.csv"), recursive=True))
    if args.limit:
        csv_paths = csv_paths[:args.limit]
    print(f"Found {len(csv_paths)} *_cells.csv file(s) under {args.input_dir}"
          f"{f' (limited to first {args.limit})' if args.limit else ''}")

    n_done, n_skipped = 0, 0
    for p in csv_paths:
        print(f"\n{os.path.basename(p)}:")
        try:
            ok = process_one(p, args.puncta_channel, args.granule_blob_channel,
                              args.puncta_min_diameter_um, args.puncta_max_diameter_um,
                              args.puncta_log_threshold_rel, args.granule_blob_min_diameter_um,
                              args.granule_blob_max_eccentricity, args.granule_blob_min_solidity,
                              args.granule_blob_min_intensity_ratio, args.granule_blob_mask_expansion_px,
                              args.overwrite)
            if ok:
                n_done += 1
            else:
                n_skipped += 1
        except Exception as e:
            print(f"  FAILED: {e}")
            n_skipped += 1

    print(f"\nDone: {n_done} updated, {n_skipped} skipped/failed, out of {len(csv_paths)}")


if __name__ == "__main__":
    main()
