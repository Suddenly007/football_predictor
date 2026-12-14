import subprocess
import sys
import tempfile
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
SCRIPT = ROOT / "form_predictor.py"

LEAGUES = {
    "E0": "England - Premier League",
    "E1": "England - Championship",
    "E2": "England - League One",
    "E3": "England - League Two",
    "SC0": "Scotland - Premiership",
    "SC1": "Scotland - Championship",
    "SC2": "Scotland - League One",
    "SC3": "Scotland - League Two",
    "D1": "Germany - Bundesliga",
    "D2": "Germany - 2. Bundesliga",
    "I1": "Italy - Serie A",
    "I2": "Italy - Serie B",
    "SP1": "Spain - La Liga",
    "SP2": "Spain - La Liga 2",
    "F1": "France - Ligue 1",
    "F2": "France - Ligue 2",
    "N1": "Netherlands - Eredivisie",
    "B1": "Belgium - Pro League",
    "P1": "Portugal - Primeira Liga",
    "T1": "Turkey - Super Lig",
    "G1": "Greece - Super League",
    "EC": "England - National League",
    "ARG": "Argentina",
    "AUT": "Austria",
    "BRA": "Brazil",
    "CHN": "China",
    "DNK": "Denmark",
    "FIN": "Finland",
    "IRL": "Ireland",
    "JPN": "Japan",
    "MEX": "Mexico",
    "NOR": "Norway",
    "POL": "Poland",
    "ROU": "Romania",
    "RUS": "Russia",
    "SWE": "Sweden",
    "SWZ": "Switzerland",
    "USA": "USA - MLS",
}

st.set_page_config(page_title="Football Predictor", page_icon="⚽", layout="wide")
st.title("⚽ Football Prediction System")
st.caption("Powered by your form_predictor.py model")

mode = st.sidebar.radio("Choose tool", ["Upcoming match predictions", "Historical backtest"])

if mode == "Upcoming match predictions":
    st.subheader("Generate predictions")
    selected_date = st.date_input("Fixture date", value=date.today())
    selected_leagues = st.multiselect(
        "Leagues",
        options=list(LEAGUES.keys()),
        default=["E0", "SP1"],
        format_func=lambda code: f"{code} — {LEAGUES[code]}",
    )
    model = st.selectbox("Goal prediction model", ["rating", "decay", "form"], index=0)
    stat_model = st.selectbox("Shots/corners/fouls model", ["rating", "form"], index=0)

    if st.button("Generate predictions", type="primary", disabled=not selected_leagues):
        with st.spinner("Downloading match data and calculating predictions..."):
            with tempfile.TemporaryDirectory() as temp_dir:
                csv_path = Path(temp_dir) / "predictions.csv"
                command = [
                    sys.executable, str(SCRIPT), "fixtures", "--auto",
                    "--date", selected_date.isoformat(),
                    "--leagues", ",".join(selected_leagues),
                    "--model", model,
                    "--stat-model", stat_model,
                    "--csv", str(csv_path),
                ]
                result = subprocess.run(
                    command, cwd=ROOT, capture_output=True, text=True, timeout=240
                )
                if result.returncode != 0:
                    st.error("The predictor could not complete. Check the message below.")
                    st.code((result.stdout or "") + "\n" + (result.stderr or ""))
                elif csv_path.exists():
                    predictions = pd.read_csv(csv_path)
                    st.success(f"Generated {len(predictions)} prediction(s).")
                    st.dataframe(predictions, use_container_width=True, hide_index=True)
                    st.download_button(
                        "Download predictions CSV",
                        data=csv_path.read_bytes(),
                        file_name=f"predictions_{selected_date.isoformat()}.csv",
                        mime="text/csv",
                    )
                    with st.expander("Full model output"):
                        st.text(result.stdout)
                else:
                    st.warning("No prediction CSV was produced. The model output is shown below.")
                    st.text(result.stdout)
                    if result.stderr:
                        st.code(result.stderr)

else:
    st.subheader("Backtest model")
    league = st.selectbox(
        "League",
        options=list(LEAGUES.keys()),
        index=list(LEAGUES.keys()).index("E0"),
        format_func=lambda code: f"{code} — {LEAGUES[code]}",
    )
    model = st.selectbox("Main model setting", ["rating", "decay", "form"], index=0)
    if st.button("Run backtest", type="primary"):
        command = [sys.executable, str(SCRIPT), "backtest", "--league", league, "--model", model]
        with st.spinner("Loading historical data and running chronological backtest..."):
            result = subprocess.run(
                command, cwd=ROOT, capture_output=True, text=True, timeout=300
            )
        output = (result.stdout or "") + ("\n" + result.stderr if result.stderr else "")
        if result.returncode == 0:
            st.success("Backtest completed.")
        else:
            st.error("Backtest did not complete successfully.")
        st.code(output)

st.divider()
st.caption(
    "Research and model-evaluation tool. Predictions are estimates, not guarantees. "
    "Past performance does not establish future accuracy."
)
