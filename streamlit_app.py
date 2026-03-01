import streamlit as st
import numpy as np
import pickle
import time
import pandas as pd
import matplotlib.pyplot as plt

# Load Model
model = pickle.load(open("titanic_model.pkl","rb"))

st.set_page_config(
    page_title="🏴‍☠️ Titanic Survival Predictor",
    layout="wide",
    page_icon="🚢",
)

# --------- PIRATE CSS ---------

st.markdown("""
<style>
:root{
    --card-bg: linear-gradient(135deg, rgba(255,215,0,0.08), rgba(139,69,19,0.06));
    --accent: #d4af37;
    --muted: rgba(255,255,255,0.85);
}

/* Full page GIF background */
.stApp {
    background-image: url("https://i.pinimg.com/originals/55/87/2a/55872a22c6505d7ba62f8d88207e76d0.gif");
    background-size: cover;
    background-repeat: no-repeat;
    background-attachment: fixed;
    color: white;
}

/* Glass panel for main content */
.main {
    background: linear-gradient(180deg, rgba(0,0,0,0.55), rgba(0,0,0,0.6));
    padding: 24px;
    border-radius: 16px;
    box-shadow: 0 8px 30px rgba(0,0,0,0.6);
    backdrop-filter: blur(6px);
}

/* Hero title */
.hero {
    text-align: center;
    color: var(--accent);
    font-family: 'Trebuchet MS', Helvetica, sans-serif;
    text-shadow: 0 2px 12px rgba(0,0,0,0.8);
}
.hero h1{font-size:48px;margin:6px 0}
.hero p{color:var(--muted);margin-top:0}

/* Fancy metric cards */
.metricCard{
    background: var(--card-bg);
    border: 1px solid rgba(212,175,55,0.18);
    padding: 14px;
    border-radius: 12px;
    text-align: center;
    color: var(--muted);
    box-shadow: 0 6px 20px rgba(0,0,0,0.45);
}
.metricCard h3{margin:0;font-size:14px;color:var(--accent)}
.metricCard p{font-size:20px;margin:6px 0 0}

/* Button styling */
.stButton>button{
    background: linear-gradient(90deg,#8b4513,#5a2f10);
    color:white;
    border-radius:12px;
    height:48px;
    font-size:16px;
    border:2px solid rgba(212,175,55,0.9);
}
.stButton>button:hover{transform:translateY(-2px)}

/* Result box */
.resultBox{
    padding:18px;
    border-radius:14px;
    background: linear-gradient(90deg, rgba(34,139,34,0.15), rgba(0,0,0,0.45));
    text-align:center;
    font-size:22px;
    border: 1px solid rgba(212,175,55,0.25);
    box-shadow: 0 10px 30px rgba(0,0,0,0.5);
}

/* Small footer */
.footer{color:var(--muted);text-align:center;margin-top:14px;font-size:13px}

</style>
""", unsafe_allow_html=True)

# Header / Hero

st.markdown(
        """
        <div class='hero'>
            <h1>🏴‍☠️ Titanic Survival Prediction</h1>
            <p>Enter passenger details and consult the machine-learning oracle of the sea</p>
        </div>
        """,
        unsafe_allow_html=True,
)

st.markdown("---")

# -------- Sidebar ----------

st.sidebar.title("⚓ Ship Controls")

show_prob = st.sidebar.checkbox("Show Survival Probability",True)

auto_family = st.sidebar.checkbox("Auto Calculate Family Size",True)

st.sidebar.markdown("---")
st.sidebar.write("Model Features = 7")
st.sidebar.markdown("""
<div style='padding:10px;border-radius:8px;background:linear-gradient(90deg, rgba(139,69,19,0.06), rgba(0,0,0,0.25));border:1px solid rgba(212,175,55,0.12)'>
<strong style='color:#d4af37'>Model:</strong> Random Forest<br/>
<small style='color:rgba(255,255,255,0.75)'>Trained on Titanic dataset</small>
</div>
""",unsafe_allow_html=True)

# -------- Layout ----------

col1,col2 = st.columns(2)

with col1:

    st.subheader("Passenger Details")

    pclass = st.selectbox("Passenger Class",[1,2,3])

    sex = st.radio("Gender",["Male","Female"])

    age = st.slider("Age",1,80,25)

    sibsp = st.slider("Siblings/Spouses",0,10,0)

    parch = st.slider("Parents/Children",0,10,0)

with col2:

    st.subheader("Ticket Details")

   
    embarked = st.selectbox(
        "Embarked",
        ["Southampton","Cherbourg","Queenstown"]
    )

    if auto_family:

        family = sibsp+parch+1

        st.metric("Family Size",family)

# -------- Encoding ---------

sex = 0 if sex=="Male" else 1

if embarked=="Southampton":
    embarked=0
elif embarked=="Cherbourg":
    embarked=1
else:
    embarked=2


input_data = np.array([[
    pclass,
    sex,
    age,
    sibsp,
    parch,
    embarked
]])

# -------- Data Loader (for visualizations) ---------
@st.cache_data
def load_data(path="titanic.csv"):
    try:
        df = pd.read_csv(path)
    except Exception:
        df = None
    return df

df = load_data()
# -------- Live Preview --------

st.markdown("---")

st.subheader("Passenger Profile")

colA,colB,colC = st.columns(3)

colA.markdown(f"<div class='metricCard'><h3>Class</h3><p>{pclass}</p></div>", unsafe_allow_html=True)
colB.markdown(f"<div class='metricCard'><h3>Age</h3><p>{age}</p></div>", unsafe_allow_html=True)
colC.markdown(f"<div class='metricCard'><h3>Family Size</h3><p>{sibsp+parch+1}</p></div>", unsafe_allow_html=True)


# -------- Data Visualization ---------

st.markdown("---")
st.subheader("Data Visualization")

if df is None:
    st.info("No `titanic.csv` found in workspace for visualizations.")
else:
    # ensure common columns exist and create family size
    if "SibSp" in df.columns and "Parch" in df.columns:
        df["FamilySize"] = df["SibSp"].fillna(0) + df["Parch"].fillna(0) + 1

    colx, coly = st.columns(2)

    with colx:
        st.markdown("**Survival Counts**")
        if "Survived" in df.columns:
            counts = df["Survived"].map({0: "Died", 1: "Survived"}).value_counts()
            st.bar_chart(counts)

        st.markdown("**Survival Rate by Class**")
        if "Pclass" in df.columns and "Survived" in df.columns:
            rate_by_class = df.groupby("Pclass")["Survived"].mean()
            st.bar_chart(rate_by_class)

    with coly:
        st.markdown("**Age Distribution by Outcome**")
        if "Age" in df.columns and "Survived" in df.columns:
            fig, ax = plt.subplots()
            survived_age = df[df["Survived"] == 1]["Age"].dropna()
            died_age = df[df["Survived"] == 0]["Age"].dropna()
            if not survived_age.empty:
                ax.hist(survived_age, bins=20, alpha=0.6, label="Survived")
            if not died_age.empty:
                ax.hist(died_age, bins=20, alpha=0.6, label="Died")
            ax.legend()
            st.pyplot(fig)

        st.markdown("**Family Size vs Survival Rate**")
        if "FamilySize" in df.columns and "Survived" in df.columns:
            fam_rate = df.groupby("FamilySize")["Survived"].mean()
            st.line_chart(fam_rate)


# -------- Prediction ---------

if st.button("🏴‍☠️ Predict Survival"):

    with st.spinner("Consulting the spirits of the sea..."):
        time.sleep(1)
        prediction = model.predict(input_data)
        probability = model.predict_proba(input_data)[0]

    st.markdown("---")

    if prediction[0] == 1:
        st.markdown("""
        <div class='resultBox'>
        🟢 PASSENGER SURVIVED
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class='resultBox'>
        🔴 PASSENGER DID NOT SURVIVE
        </div>
        """, unsafe_allow_html=True)

    # -------- Probability ---------
    if show_prob:
        st.subheader("Survival Probability")
        st.progress(float(probability[1]))
        st.write("Survival Chance:", round(probability[1] * 100, 2), "%")
        st.write("Death Chance:", round(probability[0] * 100, 2), "%")

    # Record prediction history in session state for live graphs
    if "pred_history" not in st.session_state:
        st.session_state.pred_history = []
    st.session_state.pred_history.append({
        "time": pd.Timestamp.now(),
        "pclass": int(pclass),
        "sex": int(sex),
        "age": int(age),
        "sibsp": int(sibsp),
        "parch": int(parch),
        "embarked": int(embarked),
        "surv_prob": float(probability[1]),
        "pred": int(prediction[0])
    })

    # Live prediction charts
    st.subheader("Live Prediction Graphs")
    hist = pd.DataFrame(st.session_state.pred_history)
    if not hist.empty:
        hist = hist.set_index("time")
        st.line_chart(hist["surv_prob"])
        last = hist.iloc[-1]
        st.write("Latest prediction details:")
        st.metric("Survival Probability", f"{last.surv_prob*100:.2f}%")
        st.bar_chart(pd.DataFrame({"Survive": [last.surv_prob], "Die": [1 - last.surv_prob]}))

# -------- Warnings ----------

if age<10:

    st.info("Children had higher survival chances")

if pclass==3:

    st.warning("3rd class passengers had lower survival chances")

# -------- Footer ----------

st.markdown("---")

st.write("⚓ Machine Learning Model: Random Forest")
st.markdown("""
<div class='footer'>
Built with ❤️ — try different passenger settings and watch the live chart update.
</div>
""", unsafe_allow_html=True)