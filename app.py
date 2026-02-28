import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# Load dataset
df = pd.read_csv("cancer_pred.csv")
label_enc = LabelEncoder()

# Preprocessing
df['SMOKING'] = label_enc.fit_transform(df['SMOKING'])
df['GENDER'] = label_enc.fit_transform(df['GENDER'])
df['CANCER'] = label_enc.fit_transform(df['CANCER'])

# App Title
st.title("🧬 Cancer Prediction System")
st.markdown("Predict your cancer risk based on lifestyle and health factors.")

# Sidebar for navigation
section = st.sidebar.radio("Go to", ["🔍 Data Overview", "📊 Visual Analysis", "🧠 Predict Cancer"])

if section == "🔍 Data Overview":
    st.subheader("Dataset Overview")
    st.write(df.head())
    st.write("Data Summary:")
    st.write(df.describe())
    st.write("Null values:")
    st.write(df.isnull().sum())

elif section == "📊 Visual Analysis":
    st.subheader("Graphical Analysis")

    st.markdown("### Smoking by Gender")
    fig1 = plt.figure()
    sns.barplot(x='GENDER', y='SMOKING', data=df, palette='Blues')
    plt.title("Smoking by Gender")
    st.pyplot(fig1)

    st.markdown("### Age-wise Cancer Incidence")
    fig2 = plt.figure()
    sns.barplot(x='CANCER', y='AGE', data=df, palette='Oranges')
    plt.title("Age vs Cancer")
    st.pyplot(fig2)

    st.markdown("### Alcohol Consumption and Cancer")
    fig3 = plt.figure()
    sns.barplot(x='CANCER', y='ALCOHOL_CONSUMING', data=df, palette='Purples')
    plt.title("Alcohol and Cancer")
    st.pyplot(fig3)

elif section == "🧠 Predict Cancer":
    st.subheader("Cancer Risk Prediction")
    
    st.markdown("**Please input your details:**")

    gender = st.selectbox("Gender", ["Male", "Female"])
    age = st.slider("Age", 10, 100, 25)
    smoking = st.selectbox("Do you smoke?", ["No", "Yes"])
    yellow_fingers = st.selectbox("Do you have yellow fingers?", ["No", "Yes"])
    anxiety = st.selectbox("Do you have anxiety?", ["No", "Yes"])
    peer_pressure = st.selectbox("Peer pressure?", ["No", "Yes"])
    fatigue = st.selectbox("Fatigue?", ["No", "Yes"])
    alcohol = st.selectbox("Alcohol consumption?", ["No", "Yes"])
    short_breath = st.selectbox("Shortness of breath?", ["No", "Yes"])
    swallowing = st.selectbox("Swallowing difficulty?", ["No", "Yes"])
    chest_pain = st.selectbox("Chest pain?", ["No", "Yes"])

    input_data = [[
        0 if gender == "Male" else 1,
        age,
        1 if smoking == "Yes" else 0,
        1 if yellow_fingers == "Yes" else 0,
        1 if anxiety == "Yes" else 0,
        1 if peer_pressure == "Yes" else 0,
        1 if fatigue == "Yes" else 0,
        1 if alcohol == "Yes" else 0,
        1 if short_breath == "Yes" else 0,
        1 if chest_pain == "Yes" else 0,
        1 if swallowing == "Yes" else 0
    ]]

    if st.button("Predict"):
        # Model training
        features = ['GENDER', 'AGE', 'SMOKING', 'YELLOW_FINGERS', 'ANXIETY',
                    'PEER_PRESSURE', 'FATIGUE', 'ALCOHOL_CONSUMING', 'SHORTNESS_OF_BREATH',
                    'CHEST_PAIN', 'SWALLOWING_DIFFICULTY']
        X = df[features]
        y = df['CANCER']
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)

        prediction = model.predict(input_data)
        if prediction[0] == 0:
            st.success("🎉 You are likely **not** at risk of cancer.")
        else:
            st.error("⚠️ You are likely at **risk** of cancer. Please consult a medical professional.")


# Optional Footer
st.markdown("---")

st.markdown("Created with ❤️ using Streamlit")
st.markdown("Created by  Mo.Sameer,Gurmit Singh,Nitish Kumar")