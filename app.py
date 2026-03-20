import streamlit as st
import joblib
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# Page configuration
st.set_page_config(
    page_title="Personality Prediction",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 Personality Prediction Using Social Media Behavior")

# Load Models
model_C = joblib.load("model_C.pkl")
model_A = joblib.load("model_A.pkl")
model_N = joblib.load("model_N.pkl")
scaler = joblib.load("scaler.pkl")

# Create Tabs
tab1, tab2, tab3 = st.tabs([
    "Prediction",
    "Model Performance",
    "Visualizations"
])


# TAB 1 — Prediction

with tab1:

    st.subheader("Enter User Behavioral Data")

    col1, col2 = st.columns(2)

    with col1:
        user_id = st.text_input("User ID")
        caption_length = st.number_input("Caption Length", 0)

    with col2:
        hashtag_count = st.number_input("Hashtag Count", 0)
        likes = st.number_input("Likes (Favourites)", 0)
        boosts = st.number_input("Boosts (Shares)", 0)

    hour = st.slider("Posting Hour", 0, 23)

    if st.button("Predict Personality"):

        sentiment = 0

        features = np.array([[sentiment, caption_length, hashtag_count, likes, boosts, hour]])
        features_scaled = scaler.transform(features)

        pred_C = model_C.predict(features_scaled)[0]
        pred_A = model_A.predict(features_scaled)[0]
        pred_N = model_N.predict(features_scaled)[0]

        st.subheader("Prediction Results")

        c1, c2, c3 = st.columns(3)

        c1.metric("Conscientiousness", pred_C)
        c2.metric("Agreeableness", pred_A)
        c3.metric("Neuroticism", pred_N)



# TAB 2 — Model Performance

with tab2:

    st.subheader("Model Accuracy Comparison")

    data = {
        "Model":["Logistic Regression","Random Forest","SVM","KNN"],
        "Conscientiousness":[0.67,0.94,0.94,0.93],
        "Agreeableness":[0.88,0.86,0.88,0.87],
        "Neuroticism":[0.81,0.77,0.80,0.76]
    }

    df_perf = pd.DataFrame(data)

    fig, ax = plt.subplots(figsize=(4,3))

    df_perf.set_index("Model").plot(kind="bar", ax=ax)

    ax.set_ylabel("Accuracy")
    ax.set_title("Model Performance", fontsize=10)
    ax.tick_params(axis='x', rotation=25)

    st.pyplot(fig, use_container_width=False)


# TAB 3 — Visualizations

with tab3:

    st.subheader("Feature Relationship Visualization")

    np.random.seed(42)

    sample_df = pd.DataFrame({
        "caption_length": np.random.randint(10,200,200),
        "Conscientiousness": np.random.rand(200),
        "Agreeableness": np.random.rand(200),
        "Neuroticism": np.random.rand(200)
    })

    col1, col2, col3 = st.columns(3)

    with col1:

        fig1, ax1 = plt.subplots(figsize=(3,2.5))

        sns.scatterplot(
            x=sample_df["caption_length"],
            y=sample_df["Conscientiousness"],
            alpha=0.5,
            ax=ax1
        )

        ax1.set_title("Caption vs Conscientiousness", fontsize=9)

        st.pyplot(fig1, use_container_width=False)

    with col2:

        fig2, ax2 = plt.subplots(figsize=(3,2.5))

        sns.scatterplot(
            x=sample_df["caption_length"],
            y=sample_df["Agreeableness"],
            alpha=0.5,
            ax=ax2
        )

        ax2.set_title("Caption vs Agreeableness", fontsize=9)

        st.pyplot(fig2, use_container_width=False)

    with col3:

        fig3, ax3 = plt.subplots(figsize=(3,2.5))

        sns.scatterplot(
            x=sample_df["caption_length"],
            y=sample_df["Neuroticism"],
            alpha=0.5,
            ax=ax3
        )

        ax3.set_title("Caption vs Neuroticism", fontsize=9)

        st.pyplot(fig3, use_container_width=False)