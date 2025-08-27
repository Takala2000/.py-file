# .py-file
Python, week 6 assignment 

Load and Explore the Dataset

import pandas as pd
from sklearn.datasets import load_iris
import matplotlib.pyplot as plt
import seaborn as sns

Load the Iris dataset
iris = load_iris()
df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
df['species'] = iris.target_names[iris.target]

Display the first few rows of the dataset
print(df.head())

Explore the structure of the dataset
print(df.info())
print(df.describe())

Check for missing values
print(df.isnull().sum())
Basic Data Analysis
Compute basic statistics of numerical columns
print(df.describe())

Group by species and compute mean of sepal length
print(df.groupby('species')['sepal length (cm)'].mean())

Identify patterns or interesting findings
print("The mean sepal length for each species is different, which could be a useful feature for classification.")
Data Visualization
Line chart (not applicable for Iris dataset, but we can plot sepal length over index)
plt.figure(figsize=(10,6))
plt.plot(df['sepal length (cm)'])
plt.title('Sepal Length Over Index')
plt.xlabel('Index')
plt.ylabel('Sepal Length (cm)')
plt.show()

Bar chart
sns.barplot(x='species', y='sepal length (cm)', data=df)
plt.title('Average Sepal Length per Species')
plt.xlabel('Species')
plt.ylabel('Sepal Length (cm)')
plt.show()

Histogram
plt.hist(df['sepal length (cm)'], bins=10)
plt.title('Distribution of Sepal Length')
plt.xlabel('Sepal Length (cm)')
plt.ylabel('Frequency')
plt.show()

Scatter plot
sns.scatterplot(x='sepal length (cm)', y='petal length (cm)', hue='species', data=df)
plt.title('Relationship between Sepal Length and Petal Length')
plt.xlabel('Sepal Length (cm)')
plt.ylabel('Petal Length (cm)')
plt.show()
Error Handling
try:
    # Load the dataset
    iris = load_iris()
    df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
    df['species'] = iris.target_names[iris.target]
except Exception as e:
    print(f"An error occurred: {e}")
