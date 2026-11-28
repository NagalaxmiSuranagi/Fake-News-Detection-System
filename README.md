# Fake News Detection System Using Machine Learning

## 1. Project Overview
The Fake News Detection System is a simple Python-based machine learning project that predicts whether a given news article is Fake News or Real News.

It uses Natural Language Processing (NLP) and machine learning techniques to analyze news text.

## 2. Technologies Used
- Python
- Machine Learning
- Natural Language Processing (NLP)
- Pandas
- Scikit-learn
- Matplotlib
- Joblib

## 3. Machine Learning Algorithm
- TF-IDF Vectorization
- Logistic Regression

## 4. Dataset
This project uses the WELFake News Dataset, containing fake and real news articles.

Note: The dataset is not included in this repository.

## 5. Project Features
- Accepts news text from the user.
- Converts text into numerical features using TF-IDF.
- Predicts whether the news is Fake or Real.
- Displays model confidence.
- Generates a confusion matrix and performance graph.

## 6. How to Run the Project

Install the required libraries:

```bash
pip install pandas scikit-learn matplotlib joblib
```

Run the application:

```bash
python main.py
```

To train the model again:

```bash
python train_model.py
```

## 7. Project Structure

```text
Fake_News_Detection_System/
│
├── dataset/
├── model/
│   ├── fake_news_model.pkl
│   ├── tfidf_vectorizer.pkl
│   ├── confusion_matrix.png
│   └── performance_graph.png
│
├── main.py
├── train_model.py
├── requirements.txt
└── README.md
```

## 8. Output
The application displays:
- Prediction: FAKE NEWS or REAL NEWS
- Model Confidence: Percentage

## 9. Conclusion
This project demonstrates how machine learning and NLP can be used to classify news articles based on their text.

**Note:** The prediction is based on the trained model and does not independently verify whether a news article is factually true.