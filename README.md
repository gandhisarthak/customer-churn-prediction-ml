# 📊 Customer Churn Prediction using Machine Learning

## 📌 Project Overview

This project aims to predict whether a customer will leave (churn) or stay with a telecom company using machine learning techniques. The goal is to help businesses identify customers at risk of leaving and take proactive actions to retain them.

---

## 📁 Dataset

* Source: Kaggle – Telco Customer Churn Dataset
* Rows: ~7,000 customers
* Features include:

  * Customer demographics (gender, senior citizen, etc.)
  * Account information (tenure, contract type, payment method)
  * Service usage (internet, streaming, phone services)
  * Target variable: **Churn (Yes/No)**

---

## 🛠️ Tools & Technologies

* Python
* Pandas
* Scikit-learn
* Logistic Regression

---

## 🧹 Data Preprocessing

* Converted `TotalCharges` to numeric format
* Removed missing values
* Encoded categorical variables using **One-Hot Encoding**
* Converted target variable `Churn` into binary (0 = No, 1 = Yes)
* Removed unnecessary columns like `customerID`

---

## 🤖 Model Building

* Used **Logistic Regression** for classification
* Applied **train-test split (80/20)**
* Handled class imbalance using `class_weight='balanced'`

---

## 📈 Model Evaluation

### 🔹 Default Model (Threshold = 0.5)

* Accuracy: ~74%
* High recall for churn (good at identifying customers who leave)
* Lower precision (many false positives)

---

### 🔹 Improved Model (Threshold = 0.6)

* Accuracy: ~77%
* Improved precision for churn predictions
* Better balance between precision and recall
* Reduced false positives

---

## 📊 Key Insights

* The dataset is **imbalanced**, with more customers staying than leaving
* The model performs well in identifying churn customers (high recall)
* Threshold tuning improves model reliability
* There is a trade-off between **precision and recall**, which must be balanced based on business needs

---

## 🎯 Business Impact

* Helps companies identify customers likely to churn
* Enables targeted retention strategies (discounts, offers, support)
* Reduces customer loss and increases revenue

---

## 🚀 Future Improvements

* Try advanced models (Random Forest, XGBoost)
* Perform feature selection for better performance
* Use cross-validation
* Deploy model as a web app

---

## 👨‍💻 Author

**Sarthak Gandhi**
