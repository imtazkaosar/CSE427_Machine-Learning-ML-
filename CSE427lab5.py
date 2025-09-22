# -*- coding: utf-8 -*-
"""22201950_Md.Imtaz Kaosar_CSE427Lab5.ipynb


Original file is located at
    https://colab.research.google.com/drive/15GZEtvL9gtNCarOS-02dl1lwo1YcEPhh
"""

import numpy as np
import matplotlib.pyplot as plt
from collections import Counter

from sklearn.datasets import load_iris
# https://scikit-learn.org/1.5/auto_examples/datasets/plot_iris_dataset.html

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
# https://scikit-learn.org/1.5/modules/generated/sklearn.preprocessing.StandardScaler.html

from sklearn.neighbors import KNeighborsClassifier
# https://scikit-learn.org/0.15/modules/generated/sklearn.neighbors.KNeighborsClassifier.html

from sklearn.metrics import accuracy_score

from sklearn.model_selection import cross_val_score
#splitting data into three sets (train - test - val)

iris = load_iris()
X = iris.data #features
y = iris.target #target/label/class

print(iris.feature_names)
print(iris.target_names)

# plotting the dataset
import matplotlib.pyplot as plt

_, ax = plt.subplots()
scatter = ax.scatter(iris.data[:, 0], iris.data[:, 1], c=iris.target)
ax.set(xlabel=iris.feature_names[0], ylabel=iris.feature_names[1])
_ = ax.legend(
    scatter.legend_elements()[0], iris.target_names, loc="lower right", title="Classes"
)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=3)

scaler = StandardScaler() # data won't get biased towards any large value
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

k = 5  # could have used any other k value
knn = KNeighborsClassifier(n_neighbors=k, metric = 'euclidean')
knn.fit(X_train, y_train)

y_pred = knn.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print(f'Accuracy: {accuracy:.2f}')

cross_val_accuracies = []
k_values = range(5, 21)

# Cross-validation for each k value
for k in k_values:
    knn = KNeighborsClassifier(n_neighbors=k)
    scores = cross_val_score(knn, X, y, cv=5)  # 5-fold cross-validation, cv=5 is the default value
    cross_val_accuracies.append(np.mean(scores))

# Plot cross-validation accuracy
plt.figure(figsize=(10, 6))
plt.plot(k_values, cross_val_accuracies, marker='o')
plt.xlabel('Number of Neighbors (k)')
plt.ylabel('Cross-Validation Accuracy')
plt.title('Cross-Validation Accuracy vs. Number of Neighbors (k)')
plt.xticks(k_values)
plt.grid()
plt.show()

# Find the best k value based on cross-validation
best_k_cv = k_values[np.argmax(cross_val_accuracies)]
print(f'The best k value based on cross-validation is {best_k_cv} with an accuracy of {max(cross_val_accuracies):.2f}')

"""# Implementing KNN Classifier from Scratch"""

class KNN:
    def __init__(self, k):
        """Initialize with number of neighbors"""
        self.k = k
        self.X_train = None
        self.y_train = None

    def _distance(self, a, b):
        """Compute Euclidean distance between two vectors"""
        return np.linalg.norm(a - b)

    def fit(self, X, y):
        """Store training data"""
        self.X_train = X
        self.y_train = y

    def _predict_single(self, x):
        """Predict label for a single sample"""
        # Calculate all distances to training data
        distances = np.linalg.norm(self.X_train - x, axis=1)

        # Find nearest k indices
        nearest_idxs = np.argsort(distances)[:self.k]

        # Extract their labels
        nearest_labels = self.y_train[nearest_idxs]

        # Return most common label
        return Counter(nearest_labels).most_common(1)[0][0]

    def predict(self, X):
        """Predict labels for multiple samples"""
        return np.array([self._predict_single(x) for x in X])

# Load the Iris dataset
iris = load_iris()
X = iris.data
y = iris.target

# Split the data into training and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=41)

# Initialize KNN classifier with the value of n
knn = KNN(3)

# Fit the model
knn.fit(X_train, y_train)

# Predict on the test set
y_pred = knn.predict(X_test)

accuracy = (y_pred == y_test).mean() * 100
print(f"Accuracy of custom KNN: {accuracy:.2f}%")