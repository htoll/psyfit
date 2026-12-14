import streamlit as st
import os
import shutil
import tempfile
import pandas as pd
from matplotlib.colors import LogNorm
import io
from utils import integrate_sif, plot_brightness, plot_histogram


@st.cache_data
def process_files(uploaded_files, region, threshold=1, signal="UCNP", pix_size_um=0.1, sig_threshold=0.3, min_distance = 5, roi=None,
                  crowded=False, threshold_roi=None):
    """
    Processes all uploaded .sif files and returns a dictionary of dataframes
    and images, plus a single combined dataframe for the histogram.
    """
    processed_data = {}
    all_dfs = []

    # ``integrate_sif`` reads from a path, so each upload is spilled to disk
    # first. The scratch directory is per-call and removed on the way out:
    # earlier versions wrote into a "temp/" folder beside the app that was
    # never cleaned, which grows without bound on a long-lived deployment.
    temp_dir = tempfile.mkdtemp(prefix="psyfit_sif_")

    try:
        for uploaded_file in uploaded_files:
            file_path = os.path.join(temp_dir, uploaded_file.name)
            with open(file_path, "wb") as f:
                f.write(uploaded_file.getbuffer())

            try:
                df, image_data_cps, img_meta = integrate_sif(file_path,
                                                   region=region,
                                                      threshold=threshold,
                                                   signal = signal,
                                                   pix_size_um = pix_size_um,
                                                   sig_threshold=sig_threshold,
                                                   min_distance = min_distance,
                                                   roi=roi,
                                                   crowded=crowded,
                                                   threshold_roi=threshold_roi,
                                                    )
                df["file_stem"] = os.path.splitext(uploaded_file.name)[0]
                processed_data[uploaded_file.name] = {
                    "df": df,
                    "image": image_data_cps,
                    "metadata": img_meta
                }
                all_dfs.append(df)

            except Exception as e:
                st.error(f"Error processing {uploaded_file.name}: {e}")
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

    # Combine all dataframes into a single one for the histogram
    if all_dfs:
        combined_df = pd.concat(all_dfs, ignore_index=True)
    else:
        combined_df = pd.DataFrame()

    return processed_data, combined_df
