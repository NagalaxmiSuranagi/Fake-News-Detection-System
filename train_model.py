
import pandas as pd

# Load dataset
data = pd.read_csv("dataset/WELFake_Dataset.csv")

# Remove unwanted columns
data = data.loc[:, ~data.columns.str.contains("^Unnamed")]

# Remove missing values
data = data.dropna(subset=["title", "text", "label"])

# Remove duplicate records
data = data.drop_duplicates()

# Combine title and text
data["content"] = data["title"] + " " + data["text"]

# Display dataset details
print("Dataset preprocessing completed!")
print("Total records:", len(data))

print("\nFake and Real News Count:")
print(data["label"].value_counts())

print("\nFirst five processed records:")
print(data[["content", "label"]].head())


from sklearn.feature_extraction.text import TfidfVectorizer

# Convert text into numerical features
vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=50000
)

X = vectorizer.fit_transform(data["content"])

# Output labels
y = data["label"]

print("\nTF-IDF Feature Extraction Completed!")
print("Feature matrix shape:", X.shape)


from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nDataset splitting completed!")
print("Training records:", X_train.shape[0])
print("Testing records:", X_test.shape[0])


from sklearn.linear_model import LogisticRegression

# Create and train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

print("\nMachine Learning Model Training Completed!")

# Make predictions
y_pred = model.predict(X_test)

# Evaluate model
from sklearn.metrics import accuracy_score, classification_report

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy * 100, "%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Save model and vectorizer
import joblib
import os

os.makedirs("model", exist_ok=True)

joblib.dump(model, "model/fake_news_model.pkl")
joblib.dump(vectorizer, "model/tfidf_vectorizer.pkl")

print("\nModel and vectorizer saved successfully!")

# Create confusion matrix
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

cm = confusion_matrix(y_test, y_pred)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Fake News", "Real News"]
)

display.plot()
plt.title("Fake News Detection - Confusion Matrix")
plt.savefig("model/confusion_matrix.png")
plt.close()

print("Confusion matrix graph saved successfully!")

# Create performance graph
categories = ["Fake News", "Real News"]
correct = [cm[0, 0], cm[1, 1]]
incorrect = [cm[0, 1], cm[1, 0]]

plt.figure(figsize=(8, 5))

x = [0, 1]
width = 0.35

plt.bar([i - width/2 for i in x], correct,
        width, label="Correct Predictions")

plt.bar([i + width/2 for i in x], incorrect,
        width, label="Incorrect Predictions")

plt.xticks(x, categories)
plt.title("Fake News Detection Performance")
plt.xlabel("News Category")
plt.ylabel("Number of Predictions")
plt.legend()

plt.savefig("model/performance_graph.png")
plt.close()

print("Performance graph saved successfully!")
