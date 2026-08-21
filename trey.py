from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, log_loss, roc_auc_score, classification_report
from sklearn.linear_model import LogisticRegression
import pandas as pd 
import numpy as np
import re 
from sklearn.feature_extraction.text import TfidfVectorizer
import nltk 
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import pymorphy3


nltk.download('punkt_tab')
nltk.download('punkt')  
nltk.download('stopwords') 
stop_words = set(stopwords.words('russian'))



df = pd.read_csv("spam_dataset_ru.csv")

x = df['text']
y = df['label']


def to_lower_text(text):
    return text.lower()

def remove_punctuation(text):
    return re.sub(r'[^\w\s]', '', text)

def remowe_text(text):
    return word_tokenize(text)

def remove_tokewns(tokens):
    return [word for word in tokens if word not in stop_words]


morph = pymorphy3.MorphAnalyzer()

def lemalize(tokens):
    return [morph.parse(word)[0].normal_form for word in tokens]


def processing_text(text):
    text = to_lower_text(text)
    text = remove_punctuation(text)
    tokens = remowe_text(text)
    tokens = remove_tokewns(tokens)
    tokens = lemalize(tokens)
    return " ".join(tokens)



x_train, x_test, y_train, y_test = train_test_split(x, y, 
test_size=0.2, random_state=42, stratify=y)





x_train_processed = [processing_text(doc) for doc in x_train]
x_test_processed = [processing_text(doc) for doc in x_test]

vectorizer = TfidfVectorizer()
x_train_tfidf = vectorizer.fit_transform(x_train_processed)
x_test_tfidf = vectorizer.transform(x_test_processed)

model = LogisticRegression(max_iter=1000)
model.fit(x_train_tfidf, y_train)

y_pred = model.predict(x_test_tfidf)
y_proba = model.predict_proba(x_test_tfidf)[:, 1]


print("Accuracy: ", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:   ", recall_score(y_test, y_pred))
print("F1:       ", f1_score(y_test, y_pred))
print("ROC AUC:  ", roc_auc_score(y_test, y_proba))
print("Log loss: ", log_loss(y_test, y_proba))
print("\nМатрица ошибок:\n", confusion_matrix(y_test, y_pred))
print("\nClassification report:\n", classification_report(y_test, y_pred))








