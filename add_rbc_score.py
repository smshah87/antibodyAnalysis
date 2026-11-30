"""
Adds the Max_Crosschannel_Pixel_Corr column (see
cell_analysis.compute_max_pairwise_channel_corr()) to already-processed
*_cells.csv files, without re-running Cellpose/StarDist segmentation --
needed for red-blood-cell/debris exclusion (see
call_and_plot_positivity.compute_rbc_burden()) to take effect on data
processed before that feature existed.

Why this works without --resegment: the correlation only needs the whole-cell
label mask and the preprocessed image, both of which already exist on disk
(*_cell_labels.tif and the MAX_BGSUB_*.tif cell_analysis.py produced the
first time) -- same reasoning as add_dot_density.py.

Modifies each *_cells.csv IN PLACE (adds the column, keeps everything else)
-- skips a file that already has it unless --overwrite is passed.

Usage:
    python add_rbc_score.py --input_dir "E:/histone project/.../1836"

After running, re-run Stage 2/3 (positivity calling) over the same folder --
e.g. run_full_pipeline.py with --resegment NOT passed (Stage 1 is still
skipped, cheap) so it re-pools the RBC-burden model and marker-channel GMMs
and picks up the new column.
"""

import argparse
import concurrent.futures
import glob
import os
import traceback

import tifffile

import cell_analysis as ca


def process_one(cells_csv_path, dapi_channel, overwrite):
    import pandas as pd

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
    if "Max_Crosschannel_Pixel_Corr" in df.columns and not overwrite:
        print("  SKIP: Max_Crosschannel_Pixel_Corr already present (pass --overwrite to recompute)")
        return False

    cell_labels = tifffile.imread(label_mask_path)
    image = tifffile.imread(image_path)
    label_ids = df["Cell_ID"].values.astype(int)

    n_channels = image.shape[0]
    resolved_dapi_index = (dapi_channel - 1) if dapi_channel is not None else (n_channels - 1)
    corr = ca.compute_max_pairwise_channel_corr(image, cell_labels, label_ids, resolved_dapi_index)
    df["Max_Crosschannel_Pixel_Corr"] = corr

    df.to_csv(cells_csv_path, index=False)
    print(f"  Computed Max_Crosschannel_Pixel_Corr for {len(df)} cells "
          f"(median={pd.Series(corr).median():.3f}) -> updated {cells_csv_path}")
    return True


def _process_one_worker(p, dapi_channel, overwrite):
    try:
        return p, True, process_one(p, dapi_channel, overwrite)
    except Exception:
        return p, False, traceback.format_exc()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input_dir", required=True, help="Folder to search recursively for *_cells.csv")
    parser.add_argument("--dapi_channel", type=int, default=None,
                         help="1-based DAPI channel number, same convention as elsewhere in this pipeline "
                              "(default: last channel of the image)")
    parser.add_argument("--overwrite", action="store_true",
                         help="Recompute even if Max_Crosschannel_Pixel_Corr already exists")
    parser.add_argument("--limit", type=int, default=None,
                         help="Only process the first N matching files (for a quick test run)")
    parser.add_argument("--workers", type=int, default=1,
                         help="Number of images to process in parallel (default: 1)")
    parser.add_argument("--max_tasks_per_worker", type=int, default=25,
                         help="Recycle (kill and respawn) each worker process after it has handled this "
                              "many images, instead of reusing the same one for the whole batch -- repeated "
                              "large tifffile.imread() calls in one long-lived process can eventually fail "
                              "an allocation outright (hit in practice on a ~650-image single-process run "
                              "elsewhere in this pipeline), well before this host would actually run out of "
                              "memory from live data alone. Applies even at the default --workers 1, same as "
                              "run_full_pipeline.py's own --max_tasks_per_worker")
    args = parser.parse_args()

    csv_paths = sorted(glob.glob(os.path.join(args.input_dir, "**", "*_cells.csv"), recursive=True))
    csv_paths = [p for p in csv_paths if p.endswith("_cells.csv") and not p.endswith("_cells_calls.csv")]
    if args.limit:
        csv_paths = csv_paths[:args.limit]
    print(f"Found {len(csv_paths)} *_cells.csv file(s) under {args.input_dir}"
          f"{f' (limited to first {args.limit})' if args.limit else ''}")

    n_done, n_skipped = 0, 0
    # Always through a recycled ProcessPoolExecutor, even at --workers 1 -- see
    # run_full_pipeline.py's own Stage 1/3 for the same fix and why a plain
    # in-process loop over hundreds of images isn't safe here.
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=args.workers, max_tasks_per_child=args.max_tasks_per_worker,
    ) as pool:
        futures = [pool.submit(_process_one_worker, p, args.dapi_channel, args.overwrite) for p in csv_paths]
        for future in concurrent.futures.as_completed(futures):
            p, ok, result = future.result()
            print(f"\n{os.path.basename(p)}:")
            if ok:
                n_done += 1 if result else 0
                n_skipped += 0 if result else 1
            else:
                print(f"  FAILED: {result}")
                n_skipped += 1

    print(f"\nDone: {n_done} updated, {n_skipped} skipped/failed, out of {len(csv_paths)}")


if __name__ == "__main__":
    main()
