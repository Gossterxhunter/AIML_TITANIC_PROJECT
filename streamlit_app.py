import streamlit as st
import numpy as np
import pickle
import time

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

/* Full page GIF background */

.stApp {
background-image: url("https://i.pinimg.com/originals/55/87/2a/55872a22c6505d7ba62f8d88207e76d0.gif");
background-size: cover;
background-repeat: no-repeat;
background-attachment: fixed;
}

/* Dark overlay for readability */

.main{
background: rgba(0,0,0,0.65);
padding:20px;
border-radius:15px;
}

/* Title styling */

h1{
color:gold;
text-align:center;
text-shadow: 2px 2px 10px black;
}

/* Button styling */

.stButton>button{
background:#8b4513;
color:white;
border-radius:12px;
height:50px;
font-size:18px;
border:2px solid gold;
}

/* Result box */

.resultBox{
padding:20px;
border-radius:15px;
background:rgba(0,0,0,0.8);
text-align:center;
font-size:22px;
}

</style>
""", unsafe_allow_html=True)

# Header

st.title("🏴‍☠️ Titanic Survival Prediction")
st.write("Enter passenger details and discover their fate!")

st.markdown("---")

# -------- Sidebar ----------

st.sidebar.title("⚓ Ship Controls")

show_prob = st.sidebar.checkbox("Show Survival Probability",True)

auto_family = st.sidebar.checkbox("Auto Calculate Family Size",True)

st.sidebar.markdown("---")
st.sidebar.write("Model Features = 7")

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

# -------- Live Preview --------

st.markdown("---")

st.subheader("Passenger Profile")

colA,colB,colC = st.columns(3)

colA.metric("Class",pclass)
colB.metric("Age",age)


# -------- Prediction ---------

if st.button("🏴‍☠️ Predict Survival"):

    with st.spinner("Consulting the spirits of the sea..."):

        time.sleep(1)

        prediction = model.predict(input_data)

        probability = model.predict_proba(input_data)[0]

    st.markdown("---")

    if prediction[0]==1:

        st.markdown("""
        <div class='resultBox'>
        🟢 PASSENGER SURVIVED
        </div>
        """,unsafe_allow_html=True)

    else:

        st.markdown("""
        <div class='resultBox'>
        🔴 PASSENGER DID NOT SURVIVE
        </div>
        """,unsafe_allow_html=True)


# -------- Probability ---------

    if show_prob:

        st.subheader("Survival Probability")

        st.progress(float(probability[1]))

        st.write("Survival Chance:",round(probability[1]*100,2),"%")
        st.write("Death Chance:",round(probability[0]*100,2),"%")

# -------- Warnings ----------

if age<10:

    st.info("Children had higher survival chances")

if pclass==3:

    st.warning("3rd class passengers had lower survival chances")

# -------- Footer ----------

st.markdown("---")

st.write("⚓ Machine Learning Model: Random Forest")