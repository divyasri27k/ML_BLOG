# 🚀 From Data to Decisions: Machine Learning

### Understanding How Machine Learning Predicts Customer Behaviour Using Python

![Machine Learning](https://img.shields.io/badge/Domain-Machine%20Learning-blue)
![Python](https://img.shields.io/badge/Language-Python-yellow)
![Scikit-Learn](https://img.shields.io/badge/Library-Scikit--Learn-orange)
![Status](https://img.shields.io/badge/Status-Learning%20Project-green)

## 📌 Project Overview

Machine Learning is transforming the way businesses analyse information and make decisions.

Today, e-commerce platforms collect large amounts of customer information, including browsing history, product preferences, previous purchases and shopping patterns.

By analysing this information, Machine Learning models can identify customer behaviour and estimate whether a visitor is likely to purchase a product.

This project explores the complete Machine Learning workflow through a real-world e-commerce customer purchase prediction example.

It explains how raw data can be transformed into meaningful predictions using Python and Scikit-learn.

## 🎯 Project Objectives

- Understand the fundamentals of Artificial Intelligence and Machine Learning.
- Explore different Machine Learning learning approaches.
- Understand Regression and Classification problems.
- Learn commonly used Machine Learning algorithms.
- Understand data preprocessing techniques.
- Work with numerical and categorical data.
- Implement encoding techniques.
- Understand train-test splitting.
- Build preprocessing pipelines using Scikit-learn.
- Train and evaluate a Machine Learning model.

## 🌍 Real-World Application

**E-commerce Customer Purchase Prediction**

Imagine an online shopping platform where thousands of customers visit every day.

Some customers purchase products, while others browse different items and leave without buying anything.

The platform can analyse customer information such as:

- Customer age
- Time spent on the website
- Number of products viewed
- Previous purchase history
- Device type
- Membership level

Using historical customer records, a Machine Learning classification model can learn patterns associated with purchasing behaviour.

The model can then estimate whether a new customer interaction is likely to result in a purchase.

## 📚 Topics Covered

### 1. Fundamentals of AI, ML and DL

- Artificial Intelligence
- Machine Learning
- Deep Learning
- Relationship between AI, ML and DL

### 2. Types of Machine Learning Problems

- Regression
- Classification

### 3. Learning Approaches

- Supervised Learning
- Unsupervised Learning

### 4. Machine Learning Algorithms

- Linear Regression
- Logistic Regression
- Decision Tree
- Random Forest
- K-Nearest Neighbors (KNN)
- K-Means Clustering

### 5. Model Building Workflow

- Data collection
- Feature selection
- Target variable identification
- Train-test splitting
- Model training
- Prediction
- Model evaluation

### 6. Data Preprocessing

- Handling missing values
- Numerical data preprocessing
- Categorical data preprocessing
- Standardisation
- Feature encoding

### 7. Encoding Techniques

- Nominal Encoding
- Ordinal Encoding
- One-Hot Encoding

### 8. Scikit-learn

- Pipeline
- ColumnTransformer
- SimpleImputer
- StandardScaler
- OneHotEncoder
- LogisticRegression

### 9. Model Evaluation

- Accuracy
- Precision
- Recall
- F1-score

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Machine Learning |
| Jupyter Notebook | Interactive development |

## 🔄 Machine Learning Workflow

The complete Machine Learning process follows these stages:

```text
        Problem Identification
                 |
                 ▼
          Data Collection
                 |
                 ▼
          Data Preparation
                 |
                 ▼
          Train-Test Split
                 |
                 ▼
         Data Preprocessing
                 |
                 ▼
         Algorithm Selection
                 |
                 ▼
           Model Training
                 |
                 ▼
             Prediction
                 |
                 ▼
          Model Evaluation
                 |
                 ▼
          Final Results
```

## 💻 Python Implementation

### 1. Import Required Libraries

```python
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import OneHotEncoder

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)
```

### 2. Separate Features and Target

```python
X = df.drop('Purchased', axis=1)
y = df['Purchased']
```

### 3. Split the Dataset

```python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
```

### 4. Numerical Preprocessing Pipeline

```python
num_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])
```

### 5. Categorical Preprocessing Pipeline

```python
cat_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore'))
])
```

### 6. Combine Preprocessing Pipelines

```python
preprocessor = ColumnTransformer([
    ('num', num_pipeline, numerical_columns),
    ('cat', cat_pipeline, categorical_columns)
])
```

### 7. Build and Train the Model

```python
model = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression(max_iter=1000))
])

model.fit(X_train, y_train)
```

### 8. Generate Predictions

```python
y_pred = model.predict(X_test)
```

### 9. Evaluate Model Performance

```python
print("Accuracy:", accuracy_score(y_test, y_pred))

print("Precision:", precision_score(y_test, y_pred))

print("Recall:", recall_score(y_test, y_pred))

print("F1 Score:", f1_score(y_test, y_pred))
```

**Note:** These are example code snippets. A suitable dataset, matching column names, and numerical and categorical feature lists must be prepared before running the complete implementation.

## 📊 Model Evaluation Metrics

| Metric | Description |
|---|---|
| Accuracy | Measures overall correct predictions |
| Precision | Measures how many predicted positive cases are correct |
| Recall | Measures how many actual positive cases are identified |
| F1-score | Balances precision and recall |

## 💡 Key Learnings

Through this Machine Learning learning journey, I explored:

- How machines learn patterns from historical data.
- How to identify different Machine Learning problems.
- How to prepare raw data for model training.
- How to handle missing values and categorical information.
- How to create reusable preprocessing pipelines.
- How to train models using Scikit-learn.
- How to evaluate prediction performance.

## 🏁 Conclusion

Machine Learning is not only about selecting algorithms or writing Python code. It is about understanding real-world problems and using data to develop meaningful solutions.

Through the e-commerce customer purchase prediction example, this project demonstrates how different Machine Learning concepts work together, from data preparation to prediction and evaluation.

The most important takeaway is that better decisions begin with understanding data and learning from the patterns it contains.

**Machine Learning transforms data into knowledge, and knowledge into smarter decisions.**

## 📖 References and Learning Resources

1. [Scikit-learn Documentation](https://scikit-learn.org/stable/)
2. [Pandas Documentation](https://pandas.pydata.org/docs/)
3. [NumPy Documentation](https://numpy.org/doc/)
4. [Google Machine Learning Crash Course](https://developers.google.com/machine-learning/crash-course)

## 👩‍💻 Author

**Your Name**

Machine Learning Enthusiast | Python Learner

---

⭐ If you find this learning resource useful, feel free to explore the concepts and share your feedback!
