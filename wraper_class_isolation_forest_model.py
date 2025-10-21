import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import IsolationForest

class IsolationForestWrapper(BaseEstimator, ClassifierMixin):
    """
    Wrapper for IsolationForest to enable tuning based on F2-score.
    It exposes standard classifier methods, but internally treats 'contamination' 
    as the parameter determining the classification threshold.
    """
    
    def __init__(self, n_estimators=100, max_samples='auto', contamination=0.1, max_features=1.0, random_state=42):
        # Store hyperparameters
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.contamination = contamination
        self.max_features = max_features
        self.random_state = random_state
        
        # Initialize the base estimator
        self.estimator = IsolationForest(
            n_estimators=self.n_estimators,
            max_samples=self.max_samples,
            contamination=self.contamination, # This is crucial for fit/predict consistency
            max_features=self.max_features,
            random_state=self.random_state,
            n_jobs=-1 # Use all cores for training
        )
        
    def fit(self, X, y=None):
        """
        Fits the Isolation Forest model. Note: Isolation Forest ignores y.
        We ensure X is a numpy array to avoid feature name warnings.
        """
        X_array = X.values if hasattr(X, 'values') else X
        self.estimator.fit(X_array)
        return self

    def predict(self, X):
        """
        Predicts fraud (1) or non-fraud (0) based on Isolation Forest output (+1, -1).
        
        The IsolationForest model uses the contamination parameter set in __init__
        to determine the threshold for its internal predict() method.
        
        IsolationForest Output Mapping:
        +1 (Inlier / Normal) -> 0 (Non-Fraud)
        -1 (Outlier / Anomaly) -> 1 (Fraud)
        """
        X_array = X.values if hasattr(X, 'values') else X
        y_pred_if = self.estimator.predict(X_array)
        
        # Convert Isolation Forest output (+1, -1) to standard binary (0, 1)
        # np.where(condition, value_if_true, value_if_false)
        # If output is -1 (Anomaly/Outlier), map to 1 (Fraud)
        y_pred = np.where(y_pred_if == -1, 1, 0)
        return y_pred

    def predict_proba(self, X):
        """
        Returns a pseudo-probability score based on the decision function.
        Scores closer to -1 indicate more confidence in the anomaly (Fraud).
        """
        X_array = X.values if hasattr(X, 'values') else X
        scores = self.estimator.decision_function(X_array)
        
        # Convert raw scores (high = normal, low = anomaly) to "Fraud Probability" (high = fraud)
        # We use a simple normalization based on the range of scores (this is crude but works for AUPRC)
        scores_normalized = (scores - scores.min()) / (scores.max() - scores.min())
        
        # Invert the score: 1 - normalized score -> Higher score means more anomalous (more fraud)
        pseudo_proba_fraud = 1 - scores_normalized
        
        # Return [proba_non_fraud, proba_fraud]
        return np.column_stack([1 - pseudo_proba_fraud, pseudo_proba_fraud])
    

###########################

# # --- 3. TUNING IMPLEMENTATION ---

# # Define the F2-Score as the evaluation metric (beta=2 favors recall/FN reduction)
# F2_SCORER = make_scorer(fbeta_score, beta=2)

# # Define the search space for Isolation Forest
# # We must tune the contamination parameter (the threshold for anomaly)
# IF_SEARCH_SPACE = {
#     # Number of trees (boosting faster convergence)
#     'n_estimators': Integer(200, 500), 
    
#     # The CRITICAL parameter: Expected proportion of outliers (fraud). 
#     # Must be a positive float between 0.0 and 0.5. Start near the true fraud rate.
#     'contamination': Real(0.001, 0.01, prior='log-uniform'),
    
#     # Max features to sample for each tree (often improves diversity)
#     'max_samples': Integer(100, 500), 
# }


# # Use the specialized Isolation Forest wrapper
# if_estimator = IsolationForestF2Wrapper(random_state=42)

# # Use Stratified K-Fold for robust CV on imbalanced data
# # Note: K-Fold stratification on Y is essential even if IF ignores Y in fit, 
# # because we need a stratified set for reliable F2-score evaluation.
# cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# # Set up BayesSearchCV (Bayesian Optimization)
# print("\n--- Starting Bayesian Optimization for Isolation Forest ---")

# bayes_search_if = BayesSearchCV(
#     estimator=if_estimator,
#     search_spaces=IF_SEARCH_SPACE, 
#     n_iter=50,                  
#     scoring=F2_SCORER,
#     cv=cv,
#     verbose=2,
#     random_state=42,
#     n_jobs=-1
# )

# # Run the tuning
# bayes_search_if.fit(X_train, y_train)

# # --- 4. OUTPUT RESULTS ---

# print("\n\n--- ISOLATION FOREST TUNING RESULTS ---")
# print(f"✅ Best F2 Score Achieved: {bayes_search_if.best_score_:.5f}")
# print("✅ Best Hyperparameters Found:")
# print(bayes_search_if.best_params_)