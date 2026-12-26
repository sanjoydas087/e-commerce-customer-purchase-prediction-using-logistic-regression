# E-commerce Customer Purchase Prediction

**Student:** Sanjoy Das  |  **Tool used:** Python, Jupyter Notebook, Pandas, NumPy, Matplotlib, Logistic Regression, Seaborn, Scikit-learn
## 1. Project Overview

This project focuses on predicting customer purchase behaviour using Machine Learning techniques.

The objective is to identify whether an e-commerce customer is likely to purchase a product based on their demographic information, browsing activity, shopping cart behaviour, previous purchase history, and engagement patterns.

A Logistic Regression classification model was developed to predict purchase decisions and provide useful insights that can help e-commerce businesses improve customer targeting, marketing strategies, and conversion rates.

## 2. Dataset

**Dataset Name:** Ecommerce_Purchase_Prediction_DataSet.csv

- Total Records: 10,000 rows
- Total Columns: 19
- Target Variable: Purchase
- Problem Type: Supervised Machine Learning – Binary Classification

**Dataset Features:**

The dataset contains customer information and shopping behaviour, including:

- Customer_ID
- Age
- Gender
- Device_Type
- Traffic_Source
- Membership_Type
- Payment_Method
- Session_Duration_Min
- Pages_Viewed
- Products_Viewed
- Cart_Items
- Cart_Value_INR
- Discount_Percent
- Previous_Orders
- Days_Since_Last_Visit
- Email_Open_Rate
- Customer_Rating
- Returns_Last_Year
- Purchase

**Target Variable: Purchase**

- 0 = No Purchase
- 1 = Purchase

**Target Distribution:**

- Purchase: 6,480 customers (64.8%)
- No Purchase: 3,520 customers (35.2%)

The project brief was addressed through four main activities:

1. Understand the e-commerce dataset and perform exploratory data analysis.
2. Perform data preprocessing, including missing value treatment, outlier handling, categorical encoding, and feature scaling.
3. Develop a Logistic Regression model to predict customer purchase behaviour.
4. Evaluate model performance and predict purchase decisions for new customersDataset understanding and Exploratory Data Analysis (EDA).

## 3. Data Preparation

Data preparation was performed to improve data quality and make the dataset suitable for Machine Learning.

**Data Quality Checks:**

- Checked missing values across all columns.
- Checked complete duplicate records.
- Checked duplicate Customer_ID values.
- Examined numerical and categorical data types.
- Analysed the distribution of the target variable.
- Investigated numerical features and their distributions.

**Data Quality Findings:**

- Total records: 10,000
- Total columns: 19
- Complete duplicate records: 0
- Duplicate Customer_ID values: 0
- Missing values were identified in several numerical and categorical columns.
- Individual missing-value percentages were below 3.5%.

**Feature Selection:**

A total of 15 predictor features were selected.

**Numerical Features (11):**
- Age
- Session_Duration_Min
- Pages_Viewed
- Products_Viewed
- Cart_Items
- Cart_Value_INR
- Discount_Percent
- Previous_Orders
- Days_Since_Last_Visit
- Email_Open_Rate
- Returns_Last_Year

**Categorical Features (4):**
- Gender
- Device_Type
- Traffic_Source
- Membership_Type

**Excluded Columns:**

- Customer_ID: Identifier, not a meaningful behavioural predictor.
- Payment_Method: May only be available during checkout.
- Customer_Rating: May be collected after purchase.

**Missing Value Treatment:**

- Numerical missing values were handled using median imputation.
- Categorical missing values were handled using most frequent value imputation.

**Categorical Encoding:**

One-Hot Encoding was applied to convert categorical variables into numerical representations.

**Feature Scaling:**

StandardScaler was applied to numerical features so that they were on comparable scales.

**Final Processed Dataset:**

- Numerical features: 11
- Encoded categorical features: 14
- Total processed features: 25

**Train-Test Split:**

- Training dataset: 8,000 records (80%)
- Testing dataset: 2,000 records (20%)

A separate validation dataset was created from the training data to compare classification thresholds and select the final decision threshold without using the test dataset.

## 4. Model and Evaluation Metrics

**Machine Learning Algorithm: Logistic Regression**

Logistic Regression was selected because the target variable contains two possible outcomes: Purchase (1) and No Purchase (0).

The model was trained using the processed training dataset.

**Model Configuration:**

- Algorithm: Logistic Regression
- Maximum Iterations: 1,000
- Random State: 42
- Final Decision Threshold: 0.40

**Threshold Selection:**

Three thresholds (0.30, 0.40, and 0.50) were compared using validation data.

The 0.40 threshold achieved the highest F1-Score among the three thresholds tested and was selected for final test evaluation.

**Evaluation Metrics:**

1. **Accuracy:** Measures the proportion of total predictions that were correct.

   Accuracy = (TP + TN) / (TP + TN + FP + FN)

2. **Precision:** Measures how many predicted purchasers actually purchased.

   Precision = TP / (TP + FP)

3. **Recall:** Measures how many actual purchasers were correctly identified.

   Recall = TP / (TP + FN)

4. **F1-Score:** Combines Precision and Recall into a single evaluation measure.

5. **ROC-AUC:** Measures the model's ability to distinguish between purchasers and non-purchasers across different thresholds.

**Final Test Results:**

| Evaluation Metric | Result |
|---|---:|
| Accuracy | 67.10% |
| Precision | 66.97% |
| Recall | 97.15% |
| F1-Score | 79.28% |
| ROC-AUC | 0.7085 |

**Confusion Matrix:**

| | Predicted No Purchase | Predicted Purchase |
|---|---:|---:|
| Actual No Purchase | 83 | 621 |
| Actual Purchase | 37 | 1,259 |

The model correctly identified 1,259 actual purchasers out of 1,296 purchasers in the test dataset.

## 5. Dashboard preview
![Dashboard](screenshots/dashboard.png)

## 6. Key Findings

1. **Customer Purchase Distribution:** Out of 10,000 customers, 6,480 (64.8%) made a purchase, while 3,520 (35.2%) did not purchase.

2. **High Purchase Recall:** The final model achieved 97.15% recall, correctly identifying 1,259 out of 1,296 actual purchasers in the test dataset.

3. **Prediction Accuracy:** The model achieved 67.10% accuracy on the unseen test dataset.

4. **Precision and False Positives:** Precision was 66.97%. The model predicted 1,880 customers as purchasers, but 621 of them did not actually purchase.

5. **Model Discrimination:** The ROC-AUC score of 0.7085 indicates moderate ability to distinguish between purchasers and non-purchasers.

6. **Threshold Selection:** The 0.40 decision threshold was selected based on the highest validation F1-Score among the three tested thresholds.

## 7. Recommendations

1. **Improve Customer Targeting:** Use the model's predicted purchase probabilities to identify potential purchasers and plan targeted marketing campaigns.

2. **Reduce False Positives:** Investigate why 621 non-purchasing customers were classified as purchasers. Improve the model to reduce unnecessary marketing expenditure.

3. **Personalized Marketing:** Use customer browsing behaviour, cart activity, and previous purchase history to design personalized product recommendations and promotional campaigns.

4. **Customer Engagement:** Develop strategies such as reminder emails, personalized offers, and cart-abandonment campaigns to encourage potential customers to complete purchases.

5. **Model Improvement:** Experiment with additional classification algorithms, feature engineering, and hyperparameter tuning to improve predictive performance.

6. **Threshold Optimization:** Select the decision threshold based on marketing costs, campaign objectives, and the business impact of missed purchases and false-positive predictions.

7. **Continuous Monitoring:** Regularly monitor model performance using new customer data and retrain the model when customer behaviour changes.

## 8. How to Use Analysis File

The trained Logistic Regression model can be used to estimate the probability of a customer making a purchase.

**Decision Rule:**

- Probability greater than or equal to 0.40 → Purchase (1).
- Probability below 0.40 → No Purchase (0).

This approach can help an e-commerce business identify customers who may be more likely to purchase.

**Sections Details Of this file:**  
- Objective 1:Understand the e-commerce dataset and perform exploratory data analysis.
- Objective 2:Perform data preprocessing, including missing value treatment, outlier handling, categorical encoding, and feature scaling.
- Objective 3 :Develop a Logistic Regression model to predict customer purchase behaviour.
- Objective 4 :Evaluate model performance and predict purchase decisions for new customers.
-  Business Outcomes:
   1. Step 1:Interpret Logistic Regression coefficients     
   2. Step 2: New Customer Purchase Prediction    
   3. Step 3: Real-world campaign validation.    
- Final Project Goal






## 9. Limitations

- The model is based on the available dataset and its recorded customer behaviour.
- The accuracy of predictions depends on the quality and relevance of input features.
- The model achieved moderate accuracy and ROC-AUC, indicating scope for further improvement.
- The high recall is accompanied by a relatively large number of false-positive predictions.
- Logistic Regression may not capture complex non-linear relationships between customer behaviour and purchase decisions.
- Predicted purchase probabilities are estimates and do not guarantee actual customer behaviour.
- The 0.40 threshold was selected from three validation thresholds and may not be optimal for every business situation.
- Real-world deployment requires testing with genuinely new customer records and monitoring performance over time.

---

