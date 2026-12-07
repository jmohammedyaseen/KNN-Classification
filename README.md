# KNN Classification

## Project Overview
This project uses the K-Nearest Neighbors (KNN) algorithm to classify students into two categories: Pass or Fail.

The model uses two features:
- Study Hours
- Sleep Hours

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib

## Machine Learning Algorithm
**K-Nearest Neighbors (KNN)**

KNN is a supervised machine learning algorithm used for classification. It predicts a category by looking at the nearest data points.

## Dataset
The dataset contains:
- Study hours
- Sleep hours
- Student result (Pass/Fail)

Note: This is a small, manually created practice dataset. It is intended for learning, not real-world student performance prediction.

## Project Workflow
1. Load the dataset using Pandas.
2. Separate features and target.
3. Split data into training and testing sets.
4. Scale features using StandardScaler.
5. Train the KNN classifier.
6. Predict student results.
7. Evaluate the model using accuracy, precision, recall and F1-score.
8. Visualize the dataset using Matplotlib.

## How to Run

Install the required libraries:

```bash
pip install pandas numpy scikit-learn matplotlib
```

Run the project:

```bash
python main.py
```

## Learning Outcomes
- Understanding classification.
- Understanding the KNN algorithm.
- Learning feature scaling.
- Training and testing a classification model.
- Evaluating machine learning performance.
- Visualizing data.

## Author
Mohammed Yaseen
