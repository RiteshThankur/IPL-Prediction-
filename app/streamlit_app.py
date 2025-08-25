# streamlit_app.py

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# Live scraper import (ensure live_scraper.py exists and is in PYTHONPATH)
from live_scraper import get_live_match
import requests

# -----------------------
# CONFIG - adjust if needed
# -----------------------
MODEL_DIR = r"C:\Users\rk871\Desktop\IPL Project\model_artifacts"
MODEL_FILE = os.path.join(MODEL_DIR, "rf_winner_model.joblib")
ENCODERS_FILE = os.path.join(MODEL_DIR, "label_encoders.joblib")
SAMPLE_DATA_FILE = r"C:\Users\rk871\Desktop\IPL Project\data\IPL_2022_2023.csv"  # optional sample display


@st.cache_data(show_spinner=False)
def load_artifacts(model_path=MODEL_FILE, enc_path=ENCODERS_FILE):
    if not os.path.exists(model_path) or not os.path.exists(enc_path):
        raise FileNotFoundError("Model or encoders not found. Run training notebook first.")
    model = joblib.load(model_path)
    encoders = joblib.load(enc_path)
    return model, encoders

# safe transform helper (maps unseen -> 'Unknown' if present else appends temporarily)
def safe_encode(le, val):
    val = str(val).strip()
    # If encoder has 'Unknown', map unseen to that
    if val in le.classes_:
        return int(le.transform([val])[0])
    elif 'Unknown' in le.classes_:
        return int(le.transform(['Unknown'])[0])
    else:
        # fallback: temporarily add unseen class (not persisted)
        classes = list(le.classes_) + [val]
        le_tmp = le.__class__()
        le_tmp.classes_ = np.array(classes)
        return int(le_tmp.transform([val])[0])


st.set_page_config(page_title="IPL Winner Predictor", layout="wide")
st.title("🏏 IPL Winner Predictor — Streamlit UI")
st.markdown(
    """
This app loads a trained Random Forest model and predicts the match winner given:
- **team1**, **team2**, **venue**, **season**
- Optionally **run difference** (runs_team1 - runs_team2).  
**Important**: `run_difference` leaks match outcome for post-match analysis — toggle *Pre-match mode* to disable it.
"""
)

# Load model + encoders
try:
    model, encoders = load_artifacts()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()


with st.sidebar:
    st.header("Live Match Integration")

    # Button to fetch live match
    if st.button("Fetch Live Match"):
        try:
            live = get_live_match()
        except requests.exceptions.RequestException as e:
            # Network / DNS / connection error - show readable message
            st.error(f"Network error while fetching live match: {e}")
            live = None
        except Exception as e:
            st.error(f"Error fetching live match: {e}")
            live = None

        if live:
            st.success(f"Live Match: {live.get('match', 'Unknown')}")
            st.write(f"Teams: {live.get('team1','?')} vs {live.get('team2','?')}")
            st.write(f"Venue: {live.get('venue','?')}")
            if live.get('toss_winner'):
                st.write(f"Toss Winner: {live.get('toss_winner')}")
            else:
                st.info("Toss winner not yet decided")

            # Auto-populate defaults for the selectboxes using session_state
            # We'll set session_state keys; selectboxes use these as default values later.
            st.session_state.setdefault('live_team1', live.get('team1'))
            st.session_state.setdefault('live_team2', live.get('team2'))
            st.session_state.setdefault('live_venue', live.get('venue'))
        else:
            st.warning("No live IPL match found at the moment")

    # Option: auto-refresh checkbox
    auto_refresh = st.checkbox("Auto-refresh live match every 30 sec", value=False)
    if auto_refresh:
        st.autorefresh(interval=30_000, key="live_refresh")

    st.markdown("---")


def get_options(enc, key):
    le = enc[key]
    return list(le.classes_)

teams = sorted(get_options(encoders, 'team1')) if 'team1' in encoders else []
venues = sorted(get_options(encoders, 'venue')) if 'venue' in encoders else []

# Layout: inputs in sidebar (use live defaults if available)
with st.sidebar:
    st.header("Match Input")
    # determine default indices/values
    default_team1 = st.session_state.get('live_team1', teams[0] if teams else None)
    default_team2 = st.session_state.get('live_team2', teams[1] if len(teams) > 1 else (teams[0] if teams else None))
    default_venue = st.session_state.get('live_venue', venues[0] if venues else None)

    # If default values are present in teams/venues lists, get their index; otherwise set None
    def default_index(options, default_val):
        if not options or default_val is None:
            return None
        try:
            return options.index(default_val)
        except ValueError:
            return None

    t1_idx = default_index(teams, default_team1)
    t2_idx = default_index(teams, default_team2)
    v_idx = default_index(venues, default_venue)

    team1 = st.selectbox("Team 1 (batting team in dataset)", options=teams, index=t1_idx if t1_idx is not None else 0)
    team2 = st.selectbox("Team 2", options=teams, index=t2_idx if t2_idx is not None else (1 if len(teams) > 1 else 0))
    venue = st.selectbox("Venue", options=venues, index=v_idx if v_idx is not None else 0)
    season = st.number_input("Season (year)", min_value=2008, max_value=2100, value=2022, step=1)

    pre_match = st.checkbox("Pre-match mode (disable run_difference)", value=True)

    if not pre_match:
        run_diff = st.number_input("Run difference (team1_runs - team2_runs)", value=0, step=1)
    else:
        run_diff = 0

    st.markdown("---")
    st.markdown("**Advanced:**")
    show_probs = st.checkbox("Show prediction probabilities (if model supports)", value=True)
    st.markdown(
        """
    - If you want to test unseen team/venue names, add them via the encoders or retrain the model with those names.
    - For realistic pre-match predictions, remove `run_difference` from training and use pre-match features (team form, head-to-head, players).
    """
    )

    predict_pressed = st.button("Run Prediction", type="primary", key="predict_btn")

# Make prediction when Run Prediction clicked
if predict_pressed:
    # encode inputs
    try:
        t1_enc = safe_encode(encoders['team1'], team1)
        t2_enc = safe_encode(encoders['team2'], team2)
        v_enc  = safe_encode(encoders['venue'], venue)
    except Exception as e:
        st.error(f"Encoding error: {e}")
        st.stop()

    X_sample = pd.DataFrame([{
        'team1_enc': t1_enc,
        'team2_enc': t2_enc,
        'venue_enc': v_enc,
        'run_difference': int(run_diff),
        'season': int(season)
    }])

    # Ensure feature order matches training features (common names)
    # Model expects columns: ['team1_enc','team2_enc','venue_enc','run_difference','season']
    try:
        pred_enc = model.predict(X_sample)[0]
        pred_label = encoders['winner'].inverse_transform([pred_enc])[0]
        st.success(f"🏆 Predicted Winner: **{pred_label}**")

        # show probabilities if possible
        if show_probs and hasattr(model, "predict_proba"):
            try:
                probs = model.predict_proba(X_sample)[0]
                # map encoder inverse of classes_
                winner_classes_enc = model.classes_
                # model.classes_ are encoded labels e.g. [0,1,2..]. We map to names
                label_names = [encoders['winner'].inverse_transform([int(c)])[0] for c in winner_classes_enc]
                prob_df = pd.DataFrame({'team': label_names, 'probability': probs})
                prob_df = prob_df.sort_values('probability', ascending=False).reset_index(drop=True)
                st.write("Prediction probabilities:")
                st.dataframe(prob_df)
            except Exception as e:
                st.warning("Could not compute prediction probabilities: " + str(e))
    except Exception as e:
        st.error("Prediction error: " + str(e))

# Optionally show some dataset sample / model feature importances
with st.expander("Show sample data & feature importances"):
    try:
        if os.path.exists(SAMPLE_DATA_FILE):
            sample_df = pd.read_csv(SAMPLE_DATA_FILE)
            st.write("Sample of your dataset:")
            st.dataframe(sample_df.head(10))
        else:
            st.info("Sample dataset file not found at configured path.")
    except Exception as e:
        st.warning("Could not load sample dataset: " + str(e))

    # Show feature importances if available
    try:
        if hasattr(model, "feature_importances_"):
            fi = model.feature_importances_
            feature_cols = ['team1_enc', 'team2_enc', 'venue_enc', 'run_difference', 'season']
            fi_df = pd.DataFrame({'feature': feature_cols, 'importance': fi}).sort_values('importance', ascending=False)
            st.write("Feature importances:")
            st.dataframe(fi_df)
        else:
            st.info("Model does not expose feature_importances_.")
    except Exception as e:
        st.warning("Could not compute feature importances: " + str(e))

# Footer
st.markdown("---")
st.caption("Built for educational/demo purposes. For production, use proper pre-match features and larger training data.")
