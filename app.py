
import streamlit as st
import joblib

# Load saved model and vectorizer
model = joblib.load("model/fake_news_model.pkl")
vectorizer = joblib.load("model/tfidf_vectorizer.pkl")

# Page settings
st.set_page_config(page_title="Fake News Detection System")

st.title("📰 Fake News Detection System")
st.write("Enter a news article below to check the model's prediction.")

# User input
news_text = st.text_area("Enter News Article:")

# Prediction button
if st.button("Detect News"):
    if news_text.strip():
        transformed_text = vectorizer.transform([news_text])
        prediction = model.predict(transformed_text)
        probability = model.predict_proba(transformed_text)

        confidence = max(probability[0]) * 100

        if prediction[0] == 0:
            st.error("Prediction: Fake News")
        else:
            st.success("Prediction: Real News")

        st.write(f"Model Confidence: {confidence:.2f}%")