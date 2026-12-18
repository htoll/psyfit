import streamlit as st
import os
import io
from utils import integrate_sif, plot_brightness, plot_histogram, plot_all_sifs, file_uploader_with_clear
from tools.process_files import process_files
from tools import focus as focus_tool
from matplotlib.colors import LogNorm
import matplotlib
import numpy as np

def run():
    col1, col2 = st.columns([1, 2])

    with col1:
        st.header("Inputs")
        uploaded_files = file_uploader_with_clear("Upload .sif file", key="batch_convert_uploads", type=["sif"], accept_multiple_files=True)
        if uploaded_files and not isinstance(uploaded_files, list):
            uploaded_files = [uploaded_files]
        mode = st.radio("Mode", ["Single region", "Merge MCL channels"], horizontal=True,
                        key="batch_convert_mode",
                        help="Merge MCL channels splits each frame into its four "
                             "quadrant channels, registers them onto one another and "
                             "overlays the ones you pick as a color composite.")
        if mode == "Merge MCL channels":
            from tools import mcl_merge
            settings = mcl_merge.render_inputs()

    if mode == "Merge MCL channels":
        with col2:
            if st.button("Merge", key="mcl_merge_btn"):
                st.session_state.mcl_merge_go = True
            if st.session_state.get("mcl_merge_go") and uploaded_files:
                try:
                    mcl_merge.render_outputs(uploaded_files, settings)
                except Exception as e:
                    st.error(f"An error occurred: {e}")
        return

    with col1:
        threshold = st.number_input("Threshold", min_value=0, value=2, help = '''
        Stringency of fit, higher value is more selective:  
        -UCNP signal sets absolute peak cut off  
        -Dye signal sets sensitivity of blob detection
        ''')
        diagram = """ Splits sif into quadrants (256x256 px):  
        ┌─┬─┐  
        │ 1 │ 2 │  
        ├─┼─┤  
        │ 3 │ 4 │  
        └─┴─┘
        """
        region = st.selectbox("Region", options=["1", "2", "3", "4", "all"], help = diagram)
        export_format = st.selectbox("Export Format", options=["SVG","TIFF", "PNG", "JPEG"])


        signal = st.selectbox("Signal", options=["UCNP", "dye"], help= '''Changes detection method:  
                                                                - UCNP for high SNR (sklearn peakfinder)  
                                                                - dye for low SNR (sklearn blob detection)''')
        nice_cmaps = ["viridis", "plasma", "inferno", "magma", "cividis", "hot", "gray"]
        cmap = st.selectbox("Colormap", options=nice_cmaps, index=0)

    with col2:
        show_fits = st.checkbox("Show fits")
        use_log_norm = st.checkbox("Log Image Scaling")
        norm = LogNorm() if use_log_norm else None

        univ_minmax = st.checkbox("Universal Scaling")
        if "convert" not in st.session_state:
            st.session_state.convert = False

        if st.button("Convert"):
            st.session_state.convert = True
        
        if st.session_state.convert and uploaded_files:
            try:
                processed_data, combined_df = process_files(uploaded_files, region, threshold = threshold, signal = signal)

                # Focus check: frames with wider PSFs than the rest of the upload.
                ignored_frames = focus_tool.focus_check(
                    focus_tool.frames_of(processed_data), key="batch_convert_focus",
                    groups=(focus_tool.by_quadrant(processed_data)
                            if region == "all" else None),
                    ignore_help="Leaves them out of the exported grid.",
                )
                files_to_plot = [f for f in uploaded_files if f.name not in ignored_frames]

                plot_all_sifs(sif_files=files_to_plot, 
                            df_dict=processed_data,
                            show_fits=show_fits, 
                            save_format=export_format, 
                            normalization=norm,
                             univ_minmax = univ_minmax,
                             cmap = cmap)
            except Exception as e:
                st.error(f"An error occurred: {e}")


