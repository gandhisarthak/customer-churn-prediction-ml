# Customer Churn Prediction Web App using Machine Learning

## 📌 Overview
This project focuses on predicting customer churn using machine learning techniques and deploying the model as an interactive web application using Streamlit. The goal is to identify customers at risk of leaving and provide actionable business insights.

---

## 🎯 Objective
- Predict whether a customer will churn
- Identify key factors influencing churn
- Enable data-driven customer retention strategies

---

## 🛠️ Tech Stack
- Python (Pandas, NumPy)
- Machine Learning (Logistic Regression, Random Forest)
- Data Visualization (Matplotlib)
- Deployment (Streamlit)
- Scikit-learn

---

## ⚙️ Methodology

### 1. Data Preprocessing
- Handled missing values
- Selected key numerical features (tenure, MonthlyCharges, TotalCharges)
- Converted target variable into binary format

### 2. Model Training
- Trained Logistic Regression and Random Forest models
- Evaluated performance using accuracy, precision, recall, and F1-score

### 3. Model Selection
- Random Forest selected as final model based on better overall performance

### 4. Deployment
- Built an interactive web app using Streamlit
- Enabled real-time churn prediction

---

## 📊 Model Performance

### 🔹 Logistic Regression
- Accuracy: 72.5%
- Strong recall (75%) for identifying churn customers

### 🔹 Random Forest (Final Model)
- Accuracy: 75.7%
- Better balance between precision and recall

---

## 📈 Key Findings

- Dataset contains ~26% churned customers (class imbalance)
- Random Forest performs better than Logistic Regression
- Pricing and customer lifecycle are major churn drivers

---

## 🔍 Feature Importance

Top factors influencing churn:

1. Monthly Charges (39.7%)
2. Total Charges (38.8%)
3. Tenure (21.4%)

---

## 💼 Business Insights

- High monthly charges increase churn risk  
- New customers (low tenure) are more likely to churn  
- Long-term customers are more stable and loyal  
- High-value customers are at risk, leading to potential revenue loss  
- Early intervention and personalized offers can improve retention  

---

## 🎯 Business Impact

This project enables:

- Identification of high-risk customers  
- Improved customer retention strategies  
- Reduction in revenue loss  
- Data-driven decision making  

---

## 🚀 How to Run

```bash
pip install -r requirements.txt
streamlit run app.py