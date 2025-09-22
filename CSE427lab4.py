# -*- coding: utf-8 -*-
"""22201950_Md.Imtaz Kaosar_CSE427Lab04.ipynb


Original file is located at
    https://colab.research.google.com/drive/17o7NZCZH2VczdD6-O6OxW5fT-1wk1c8i
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

import warnings
warnings.filterwarnings('ignore')

# read dataset from a Google Drive File
file_link = 'https://drive.google.com/file/d/1uLtuUvWGOSSoyGrelVKH1WBbq8NzRmSo/view?usp=sharing' # the file access must have to be Public
id = file_link.split("/")[-2]
new_link = f'https://drive.google.com/uc?id={id}'
print(new_link)
df = pd.read_csv(new_link)

# Explore the dataset (optional)
print(df.head())
print(df.info())

df.head(15)

df.describe()

df.nunique()

#change categorical col to numerical col
df.dtypes
df = df[pd.to_numeric(df['BareNuc'],errors='coerce').notnull()].astype('int')
df.dtypes

X = df.iloc[:, :-1]  # all columns except the last one
y = df.iloc[:, -1]   # the last column

# Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LogisticRegression(max_iter=1000)
# https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

#check for accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))
#can also use classifiation_report metrics for more details

"""# **Implementing Logistic Regression from Scratch**




"""

X = df.drop(columns=['Class']).values
y = df['Class'].values
y = np.where(y == 2, 0, 1)
X = (X - X.mean(axis=0)) / X.std(axis=0)
print(X)
X = np.c_[np.ones(X.shape[0]), X]
weights = np.zeros(X.shape[1])
def sigmoid(z):
    return 1 / (1 + np.exp(-z))
def compute_loss(y, y_pred):
    epsilon = 1e-10
    loss = -np.mean(y * np.log(y_pred + epsilon) + (1 - y) * np.log(1 - y_pred + epsilon))
    return loss

# Gradient descent
def train(X, y, weights, lr=0.1, epochs=1000):
    for i in range(epochs):
        z = np.dot(X, weights)
        y_pred = sigmoid(z)
        error = y_pred - y
        grad = np.dot(X.T, error) / len(y)
        weights -= lr * grad
        if i % 100 == 0:
            loss = compute_loss(y, y_pred)
            print(f"Epoch {i}: Loss = {loss:.4f}")
    return weights

# Train the model
weights = train(X, y, weights)
# Predictions
y_pred = sigmoid(np.dot(X, weights)) >= 0.5
accuracy = np.mean(y_pred == y)
print(f"Final Accuracy: {accuracy:.4f}")

