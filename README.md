# Project Title: Credit Card Fraud Detection

## The Problem
This project focuses on building a robust classification model to identify fraudulent credit crad transactions in a large, highly imbalanced dataset. The primary objective is to minimize False Negatives (FN)—cases where actual fraud is missed—as these represent direct financial losses for credit card firms.

## Data
- **Source**: [Credit Card Fraud Dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- **Size**: ~ 285k anonymized transations, highly unbalanced dataset
- **Features**: It contains only numerical input variables which are the result of a PCA transformation.
    - Features V1, V2, … V28 are the principal components obtained with PCA, the only features which have not been transformed with PCA are 'Time' and 'Amount'. 
    - Feature 'Time' contains the seconds elapsed between each transaction and the first transaction in the dataset. 
    - The feature 'Amount' is the transaction Amount, this feature can be used for example-dependant cost-sensitive learning. 
    - Feature 'Class' is the response variable and it takes value 1 in case of fraud and 0 otherwise.

## Methodology
1. **Feature Engineering**: The anonymized nature of the data complicates the ability to perform logical or intentional feature engineering. That being said, I have 
2. **Adressing Class Imbalance**: Due to severe class imbalance, I explored resampling and class weights to enhance model peroformance.
3. **Model Selection**: Compared 11 algorithms, selected XGBoost
4. **Model Evaluation**: I implemented a stratified 5-fold cross-validation to maintain class representation and ensure robust model evaluation.

## 📈 Results
- **Model Performance**: RMSE = $58,000 (8.5% of mean price)
- **Business Impact**: $22,000 annual value per investor
- **Key Insight**: Location > Size for price prediction

# Credit Card Fraud Detection Project
## Project Overview
This project focuses on building a robust classification model to identify fraudulent transactions in a large, highly imbalanced dataset. The primary objective is to minimize False Negatives (FN)—cases where actual fraud is missed—as these represent direct financial losses for credit card firms.

**Key Goals:**

**Maximize the F2-Score:** The evaluation metric I've selected for evaluation these models is the F-beta score with β=2 (F2-score), which heavily weights Recall over Precision (F2 prioritizes FN reduction). It is used when minimizing false negatives is more important than minimizing false positives, such as detecting fraud, where missing a positive case (a false negative) can be more detrimental than misclassifying a negative case as positive.

**Robustness:** Implement sophisticated techniques (like Stratified Cross-Validation and intelligent resampling) to ensure model performance generalizes to unseen, imbalanced data.

**Efficiency:** I used optimized models and efficient hyperparameter tuning method to manage training time.

## Methodology & Pipeline
The most successful approach involved a robust pipeline that addresses the severe class imbalance (typically less than 0.2% fraud rate).

### Feature Engineering
Despite having laregly anonimized data (i.e. PCA features), I explored the relationship for each of these features with the target feature (Class) and with each other. I also calculated the time since last fraud charge, the local transaction density, and cyclical time cycles for each record in an attempt to uncover any information that would be helpful for the model to learn.

I then used <u>Recursive Feature Elimination with Cross Validation (RFECV)</u> to perform feature selection to manage the performance of the models as well as the training time. RFECV is a feature selection technique that automatically finds the optimal number of features for a machine learning model. It removes unimportant features to produce a simpler, more robust model that reduces overfitting and improves prediction accuracy. 

### Imbalance Handling Strategy
I Investigated two primary methods to address the class imblanace present in the dataset:

* **Synthetic Resampling:** I implemented SMOTETomek syntehtic upsampling. This method balances the training data by creating synthetic minority samples to match the majority class volume and cleaning the noise at the class boundary.
    * **<u>SMOTE (Synthetic Minority Oversampling Technique):</u>** This technique creates synthetic data points for the minority class. Instead of simply duplicating existing instances, SMOTE works by selecting a minority example and its ***k*** nearest neighbors. It then generates new, synthetic examples by taking a random point along the line segments connecting the original minority instance and its neighbors. This increases the representation of the minority class in a way that introduces variation and helps prevent overfitting.
    * **<u>Tomek Links:</u>** This is an undersampling technique that cleans up the "messy" areas in the dataset where the classes overlap. A Tomek Link is a pair of instances—one from the minority class and one from the majority class—that are each other's nearest neighbor. These links represent ambiguous data points at the boundary between classes. The Tomek Links procedure removes the majority-class instance from each link, which helps clarify the decision boundary for a classifier. 

* **Class Weights:** Class weights are used to penalize misclassification of minority class samples heavily, focusing the model's learning on fraud cases. I ensured that there was a cap on the class weights so as not to over-influence the model in a pdetrimental way. 

### Model Selection
I compared performance of the following models to select a final estimtor:
* **<u>Logistic Regression:</u>** a statistical method used to predict the probability of a binary (two-outcome) or categorical outcome based on one or more independent variables. It is a classification algorithm that uses a logistic function to map an input to a class label, often used for yes/no decisions like whether a customer will default on a loan or if a patient has a certain disease.
* **<u>Extra Trees Classifier:</u>** an ensemble learning method that builds multiple decision trees with random splits to improve predictive accuracy and control overfitting. It is similar to a Random Forest classifier, but with more randomness: instead of searching for the best split points, Extra Trees selects split values completely at random, making it potentially faster and more robust to noisy data. The final prediction is determined by the majority vote of all the individual trees.
* **<u>XGBoost Classifier:</u>** uses the gradient boosting framework to perform classification tasks. It works by sequentially building an ensemble of decision trees, with each new tree attempting to correct the errors of the previous ones, resulting in a powerful and accurate model. Key features include its high performance, built-in handling of missing data, and speed.
* **<u>CatBoost Classifier:</u>** uses gradient boosting on decision trees algorithm, with the key innovation being its superior handling of categorical features. It is an open-source library developed by Yandex that aims to provide accurate and efficient predictions by combining the power of decision trees with a unique approach to categorical data, leading to robust performance even without extensive hyperparameter tuning.  
* **<u>LGBM Classifier:</u>** uses gradient boosting on decision trees sequntially, with each new tree attempting to correct for the errors of the previous tree with the final prediction being a combination of all the trees. It is designed to be significantly faster and more memory-efficient than other gradient-boosting frameworks like XGBoost, especially when handling large datasets.
* **<u>HistGradientBoosting Classifier:</u>** a fast and scalable machine learning algorithm for classification that is an advanced implementation of gradient boosting. It uses histogram-based techniques to group continuous feature values into discrete bins, which reduces computation and memory consumption. This makes it particularly effective for large datasets, and it also has native support for missing values, which can save preprocessing time.
* **<u>Voting Classifier:</u>** an ensemble machine learning model that combines the predictions of multiple individual classifiers to produce a more robust and accurate final prediction. The core principle is leveraging the "wisdom of the crowd" by aggregating the decisions of diverse models to reduce errors and improve generalization. The voting classifier is not a standalone algorithm, but a container for other models, which are called "base classifiers".

### Model Evaluation
For model evaluation, I implemented strtified, 5-fold cross validation, with the primary evaluation metric being F2 score, with PRAUC and MCC being supporting metrics in selecting the final estimator.

* **F2 Score:** A weighted measure of precision and recall, giving twice the weight to recall than precision. It is used when minimizing false negatives is more important than minimizing false positives, such as detecting fraud, where missing a positive case (a false negative) can be more detrimental than misclassifying a negative case as positive. A perfect score is 1.
* **Precision-Recall Area Under the Curve (PRAUC) Score:** a metric that summarizes the performance of a binary classification model by measuring the area under its precision-recall curve. It is a single score that indicates how well the model identifies positive cases while minimizing false positives, making it particularly useful for imbalanced datasets where the positive class is rare, like in fraud or disease detection. A perfect score is 1.  
* **Matthews Correlation Coefficient (MCC) Score:** a metric used in machine learning to evaluate the quality of binary classifications. It provides a balanced measure of prediction quality by considering all four values from a confusion matrix: true positives (TP), true negatives (TN), false positives (FP), and false negatives (FN). An MCC score ranges from -1 to +1, where +1 indicates a perfect prediction, 0 indicates a random guess, and -1 indicates complete disagreement between the prediction and actual values. 

### Final Model Pipeline
The production-ready solution uses the Resampling Method paired with the tuned Classifier model.

**Pipeline Steps:**

* **Scaling:** MinMaxScaler applied to X (time, amount, pca features, etc) features.

* **Resampling:** SMOTETomek applied only during the .fit() stage of training to avoid avoid data leakage.

* **Classification:** training the classifier model and generating predictions for evaluation.

## Results and Performance
I ran these pipelines for each model and class imbalance method, resulting in 16 final estimators

The top three performing estimators using the SMOTETomek resampling technique are:
1. HistGradientBoosting Classifier
2. Voting Classifier (trained using all 6 other tuned models)
3. ExtraTrees Classifier

The The top three performing estimators using the class weights technique are:
1. ExtraTrees Classifier
2. LGBM Classifier
3. CatBoost Classifier

Ultimately, the <u>**Extra Trees Classifer using the class weights method**</u> to address class imbalance performs the best, both in evaluation metrics as well as training time, as SMOTETomek is compute expensive.

### Interpretation

* **F2-Score [0.872690]**
* **Optimal Threshold (t∗) to maxiimize F2 [0.26000]**
* **AUPRC [0.878418]**
* **MCC [0.881549]**
* **Recall (Sensitivity) [0.816327]:** The percentage of actual fraud cases the model correctly caught.
* **Precision [0.952381]:** The percentage of the model's "fraud" alerts that were correct.

## Environment and Execution

**Requirements**
The project requires the following libraries indicated in the requirements.txt file.

**Execution**
The final model can be evaluated using the following steps:
* Load the best tuned ExtraTrees Calssifier pipeline object.
* Call pipeline.predict_proba(X_new)[:, 1] to get raw probabilities.
* Apply the determined Optimal Threshold (t∗) to the probabilities to get final predictions.