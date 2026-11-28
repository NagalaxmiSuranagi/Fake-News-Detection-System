
import joblib

# Load trained model
model = joblib.load("model/fake_news_model.pkl")
vectorizer = joblib.load("model/tfidf_vectorizer.pkl")

print("===================================")
print("       FAKE NEWS DETECTION")
print("===================================")

# Get news article from user
news = input("Enter your news article: ")

# Convert text into numerical features
news_vector = vectorizer.transform([news])

# Predict news category
prediction = model.predict(news_vector)
probability = model.predict_proba(news_vector)

confidence = max(probability[0]) * 100

if prediction[0] == 0:
    print("\nPrediction: FAKE NEWS")
else:
    print("\nPrediction: REAL NEWS")

print("Model Confidence:", round(confidence, 2), "%")
