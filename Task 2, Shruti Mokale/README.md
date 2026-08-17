# Data Classification Using AI

## Project Overview

This project is part of the DecodeLabs Artificial Intelligence Project 2.
The objective is to build a basic classification model using a dataset and
apply supervised learning techniques.

## Objective

The main objective of this project is to predict the order status of an
order using machine learning classification.

## Dataset

The project uses an e-commerce order dataset containing 1,200 records
and 14 columns.

The target variable is:

- OrderStatus

The target contains five classes:

- Cancelled
- Delivered
- Pending
- Returned
- Shipped

## Features Used

The following features were used for classification:

- Quantity
- UnitPrice
- ItemsInCart
- TotalPrice
- Product
- PaymentMethod
- ReferralSource

## Technologies Used

- Python
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- Jupyter/VS Code

## Machine Learning Algorithm

Random Forest Classifier was used as the classification algorithm.

Categorical features were converted using One-Hot Encoding.

## Train-Test Split

The dataset was divided into:

- Training Data: 80% (960 records)
- Testing Data: 20% (240 records)

## Model Performance

The final model achieved:

- Accuracy: 19.58%

### Classification Report

The model was evaluated using:

- Precision
- Recall
- F1-score
- Accuracy

A confusion matrix was also generated to visualize the classification
performance.

## Project Workflow

Dataset
↓
Data Loading
↓
Data Understanding
↓
Feature Selection
↓
Train-Test Split
↓
Data Preprocessing
↓
Random Forest Classifier
↓
Model Training
↓
Prediction
↓
Model Evaluation
↓
Confusion Matrix

## Conclusion

A Random Forest classification model was successfully developed to predict
order status. The project demonstrates the basic supervised learning
workflow, including data preparation, model training, prediction and
evaluation.