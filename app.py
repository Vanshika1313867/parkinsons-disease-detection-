import joblib
import pandas as pd
import sklearn
import streamlit as st

st.set_page_config(page_title="Parkinson's Voice Screening", page_icon="🎙️")


@st.cache_resource
def load_bundle():
    return joblib.load("parkinsons_model.joblib")


bundle = load_bundle()
model = bundle["model"]
features = bundle["features"]
healthy = bundle["healthy_example"]
pd_ex = bundle["pd_example"]

st.title("🎙️ Parkinson's Voice Screening")
st.caption(
    "Educational demo built on the UCI Parkinson's voice dataset. "
    "It is NOT a medical device and must not be used for diagnosis."
)

trained_ver = bundle.get("sklearn_version")
if trained_ver and trained_ver != sklearn.__version__:
    st.warning(
        f"Model was trained with scikit-learn {trained_ver} but this app runs "
        f"{sklearn.__version__}. Pin the version in requirements.txt."
    )

# Fill the inputs with example values
col1, col2 = st.columns(2)
if col1.button("Load healthy example"):
    for f in features:
        st.session_state[f] = float(healthy[f])
if col2.button("Load Parkinson's example"):
    for f in features:
        st.session_state[f] = float(pd_ex[f])

st.subheader("Voice measurements")
values = {}
cols = st.columns(2)
for i, f in enumerate(features):
    values[f] = cols[i % 2].number_input(
        f,
        value=st.session_state.get(f, float(healthy[f])),
        format="%.6f",
        key=f,
    )

if st.button("Predict", type="primary"):
    row = pd.DataFrame([values], columns=features)
    pred = int(model.predict(row)[0])
    prob = float(model.predict_proba(row)[0][1])

    if pred == 1:
        st.error(f"Pattern consistent with Parkinson's  (probability {prob:.1%})")
    else:
        st.success(f"Pattern consistent with healthy voice  (probability of Parkinson's {prob:.1%})")
    st.progress(prob)
    st.caption("Only a doctor can diagnose Parkinson's disease.")