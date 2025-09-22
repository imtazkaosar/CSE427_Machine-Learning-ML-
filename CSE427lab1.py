# -*- coding: utf-8 -*-
"""22201950_Md.Imtaz Kaosar_CSE427Lab1.ipynb



Original file is located at
    https://colab.research.google.com/drive/1Hzr4qXpAz5_FDBRkbdLwGbObxyAnGDnr
"""

import numpy as np

#1
a = np.random.randint(1, 101, 20)
b = np.random.randint(1, 101, 20)
print("a:", a)
print("b:", b)

#2
a = a.reshape(5, 4)
b = b.reshape(5, 4)
print("a:\n", a)
print("b:\n", b)

#3
a_scalar_multi = a*2
b_scalar_multi = b*3
print("a:\n", a_scalar_multi)
print("b:\n", b_scalar_multi)

#4
b_mod = b.T
c = np.dot(a, b_mod)
print("c:\n",c)

#5
print("column 2 and 3 of c:\n", c[:, 1:3])
print("c using slicing:\n",c[:])

#6
largest_element = np.max(c)
index_of_largest_element = np.unravel_index(np.argmax(c), c.shape)
print("largest_element", largest_element)
print("index", index_of_largest_element)

#7
c_1_Dimention = c.flatten()
print("flattened version:\n",c_1_Dimention)

import pandas as pd

from google.colab import files
uploaded = files.upload()

#1
df = pd.read_csv("subject_scores.csv")

#2
print("First 5 row:\n",df.head())

#3
print("summary fo dataset:\n")
print(df.info())

#4
print("null value in each column:\n")
print(df.isnull().sum())

#5
df["Math"]=df["Math"].fillna(df["Math"].mean())

#6
print("Math score of all Student")
print(df["Math"])

import matplotlib.pyplot as plt

#1
temperature_dhaka = [25,34,21,45,28,6,43,18,7,2]
humidity_dhaka = [28, 25,29,20, 26, 50, 19, 29, 52, 55]
plt.figure(figsize=(6,4))
plt.scatter(temperature_dhaka, humidity_dhaka, color="red",marker="*")
plt.title("Temperature vs Humidity (Dhaka)")
plt.xlabel("Temprature(°C)")
plt.ylabel("Humidity(%)")
plt.grid(True)
plt.show()

#2
study_hours = [2,3,4,4, 5, 6, 7, 7, 8, 9, 9, 10, 11, 11, 12]
marks1 = [6, 10, 15, 20, 34, 44, 55, 60, 55, 67, 70, 80, 90, 99, 100]
plt.figure(figsize=(12, 8))
plt.plot(study_hours, marks1, marker="o")
plt.title("Study Hours vs Marks")
plt.xlabel("study Hours")
plt.ylabel("Marks")
plt.grid(True)
plt.show()

#3
subjects = ['Maths', 'English', 'Science', 'Physics', 'Computer']
marks2 = [89, 90, 45, 78, 99]
plt.figure(figsize=(8,5))
plt.barh(subjects, marks2, color="blue")
plt.title("Scores by subject (Horizontal)")
plt.xlabel("Marks")
plt.show()

#4
subjects = ['Maths', 'English', 'Science', 'Physics', 'Computer']
marks2 = [89, 90, 45, 78, 99]
colors=["red","green","blue","orange","purple"]
plt.figure(figsize=(8,5))
plt.bar(subjects, marks2, color=colors)
plt.title("Scores by subject (Vertical)")
plt.ylabel("Marks")
plt.show()

#5
plt.figure(figsize=(16, 12))
# Subplot 1 - Scatter plot
plt.subplot(2, 2, 1)
plt.scatter(temperature_dhaka, humidity_dhaka, color='red', marker='*')
plt.title('Temp vs Humidity')
plt.xlabel('Temp')
plt.ylabel('Humidity')
# Subplot 2 - Line plot
plt.subplot(2, 2, 2)
plt.plot(study_hours, marks1, marker='o')
plt.title('Study Hours vs Marks')
plt.xlabel('Hours')
plt.ylabel('Marks')
# Subplot 3 - Horizontal
plt.subplot(2, 2, 3)
plt.barh(subjects, marks2, color='skyblue')
plt.title('Subject Scores (H)')
# Subplot 4 - Vertical
plt.subplot(2, 2, 4)
plt.bar(subjects, marks2, color=colors)
plt.title('Subject Scores (V)')
plt.tight_layout()
plt.show()