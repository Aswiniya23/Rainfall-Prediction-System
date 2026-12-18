# Machine Learning-Based Rainfall Prediction System

## 1. Project Overview

This project implements a Machine Learning-Based Rainfall Prediction System using Australian weather data.

The system analyzes historical weather observations and predicts whether it will rain tomorrow based on weather parameters.

The implementation follows the methodology discussed in the IEEE research paper:

"Machine Learning-Based Rainfall Prediction: Unveiling Insights and Forecasting for Improved Preparedness" (IEEE Access, 2023).

## 2. Objectives

- Analyze historical weather data.
- Perform data preprocessing and outlier analysis.
- Identify important weather features.
- Train and evaluate multiple Machine Learning models.
- Apply ANN and LSTM models.
- Perform K-Means clustering and PCA analysis.
- Develop a Flask-based rainfall prediction application.

## 3. Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- TensorFlow / Keras
- Flask
- HTML
- CSS

## 4. Dataset

Dataset: WeatherAUS

- Total original records: 145,460
- Original features: 23
- Dataset period: December 2008 – June 2017
- Target variable: RainTomorrow

Target values:
- 0 – No Rain
- 1 – Rain

RainTomorrow is classified as Yes when the next day's rainfall is at least 1 mm.

## 5. Project Workflow

1. Dataset Collection
2. Dataset Information Analysis
3. Missing Value Removal
4. Date Processing
5. Categorical Encoding
6. Outlier Visualization
7. Skewness Analysis
8. IQR Outlier Analysis
9. Extreme Value Analysis
10. Combined Outlier Analysis
11. Correlation Analysis
12. Decision Tree Feature Selection
13. Selected Feature Dataset Creation
14. Quantile Transformation
15. Train-Test Splitting
16. Machine Learning Model Training
17. Model Evaluation
18. 10-Fold Cross-Validation
19. Hyperparameter Tuning
20. ANN Training and Evaluation
21. LSTM Training and Evaluation
22. K-Means Clustering
23. PCA Analysis
24. Flask Web Application Development

## 6. Machine Learning Algorithms

The following algorithms are implemented:

- Naive Bayes
- Decision Tree
- Support Vector Machine (SVM)
- Random Forest
- Logistic Regression
- Artificial Neural Network (ANN)
- Long Short-Term Memory (LSTM)

## 7. Clustering and Dimensionality Reduction

### K-Means Clustering
K-Means clustering is performed with five clusters to analyze rainfall and temperature patterns.

### Principal Component Analysis (PCA)
PCA is applied to weather features to reduce dimensionality and visualize patterns using two principal components.

## 8. Model Performance

### Tuned Random Forest

| Metric | Score |
|---|---:|
| Accuracy | 88.70% |
| Precision | 76.24% |
| Recall | 37.14% |
| F1 Score | 49.95% |
| ROC AUC | 88.08% |

### ANN – All Features

| Metric | Score |
|---|---:|
| Accuracy | 87.97% |
| Precision | 71.85% |
| Recall | 34.11% |
| F1 Score | 46.26% |
| ROC AUC | 87.22% |

### LSTM

| Metric | Score |
|---|---:|
| Accuracy | 75.81% |
| Precision | 28.61% |
| Recall | 80.66% |
| F1 Score | 42.24% |
| ROC AUC | 84.81% |

Note: The LSTM uses a separate group-based sequence split, while the other models use a stratified random train-test split. Therefore, their results are not directly comparable.

## 9. Flask Web Application

A Flask application is developed to predict tomorrow's rainfall.

The application accepts weather parameters such as:

- Location
- Temperature
- Rainfall
- Evaporation
- Sunshine
- Wind Direction
- Wind Speed
- Humidity
- Atmospheric Pressure
- Cloud Coverage
- Rain Today
- Month

The trained tuned Random Forest pipeline is integrated into the application.

The application displays either:

- Rain Tomorrow
- No Rain Tomorrow

Input validation is also implemented.

## 10. How to Run the Project

### Step 1: Create Virtual Environment

```bash
py -3.11 -m venv venv
```

### Step 2: Activate Virtual Environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Run Flask Application

```bash
python flask_app/app.py
```

### Step 5: Open in Browser

```text
http://127.0.0.1:5000
```

Enter the weather details and click Predict Rainfall.

## 11. Project Structure

```text
Rainfall_Prediction/
│
├── dataset/
│   ├── weatherAUS.csv
│   ├── weatherAUS_processed.csv
│   ├── weatherAUS_encoded.csv
│   ├── weatherAUS_outlier_removed.csv
│   ├── weatherAUS_selected.csv
│   └── model_data/
│
├── src/
│   ├── dataset_info.py
│   ├── dataset_preprocessing.py
│   ├── outlier_analysis.py
│   ├── skewness_analysis.py
│   ├── iqr_analysis.py
│   ├── extreme_value_analysis.py
│   ├── combined_outlier_analysis.py
│   ├── correlation_analysis.py
│   ├── feature_selection.py
│   ├── selected_features.py
│   ├── data_transformation.py
│   ├── model_training.py
│   ├── model_evaluation.py
│   ├── roc_analysis.py
│   ├── cross_validation.py
│   ├── hyperparameter_tuning.py
│   ├── tuned_model_evaluation.py
│   ├── ann_training.py
│   ├── ann_evaluation.py
│   ├── prepare_lstm_data.py
│   ├── lstm_training.py
│   ├── lstm_evaluation.py
│   ├── kmeans_clustering.py
│   └── pca_analysis.py
│
├── models/
│
├── flask_app/
│   ├── app.py
│   └── templates/
│       └── index.html
│
├── results/
│
├── requirements.txt
└── README.md
```

## 12. Conclusion

This project demonstrates the application of Machine Learning and Deep Learning techniques for rainfall prediction using historical Australian weather observations.

Multiple algorithms are trained and evaluated using different performance metrics. A Flask web application is developed to demonstrate rainfall prediction using the tuned Random Forest model.