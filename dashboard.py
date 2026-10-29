import pandas as pd
import streamlit as st

from scripts import CSV_COLUMNS, DATA_DIR, SAMPLE_RATE_HZ

MAX_PLOT_POINTS = 2_000

st.set_page_config(page_title="Red Pitaya Data", layout="wide")
st.title("Red Pitaya signal dashboard")
st.caption(
    "Channel 1: piezo 1 | Channel 2: piezo 2 | "
    f"Sample rate: {SAMPLE_RATE_HZ:,} samples/s per channel"
)
st.warning(
    "The TCP decoder currently assumes headerless, little-endian, interleaved "
    "signed 16-bit samples (Channel 1 then Channel 2). Confirm this against "
    "the stream server or a known capture before relying on the channel labels. "
    "Values are raw counts; voltage scaling is not applied."
)


@st.fragment(run_every="1s")
def show_capture() -> None:
    csv_files = sorted(
        DATA_DIR.glob("redpitaya_*.csv"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not csv_files:
        st.info(f"No captures found yet. Start scripts.py to save data in {DATA_DIR}.")
        return

    selected_file = st.selectbox(
        "Capture file",
        csv_files,
        format_func=lambda path: path.name,
    )
    capture = pd.read_csv(selected_file)
    missing_columns = set(CSV_COLUMNS).difference(capture.columns)
    if missing_columns:
        st.error(
            "This CSV does not match the format produced by scripts.py. "
            f"Missing columns: {', '.join(sorted(missing_columns))}"
        )
        return

    if capture.empty:
        st.info("Waiting for the first complete sample pair...")
        return

    plot_points = st.slider(
        "Samples shown per channel",
        min_value=100,
        max_value=MAX_PLOT_POINTS,
        value=MAX_PLOT_POINTS,
        step=100,
    )
    visible = capture.tail(plot_points)
    st.metric("Sample pairs saved", f"{len(capture):,}")

    channel_1, channel_2 = st.columns(2)
    with channel_1:
        st.subheader("Channel 1 — Piezo")
        st.line_chart(visible.set_index("time_s")["channel_1_raw"])
    with channel_2:
        st.subheader("Channel 2 — Accelerometer")
        st.line_chart(visible.set_index("time_s")["channel_2_raw"])


show_capture()
