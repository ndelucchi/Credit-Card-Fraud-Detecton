import pandas as pd

from xgboost import XGBClassifier

from sklearn.feature_selection import RFECV
from sklearn.model_selection import StratifiedKFold
from sklearn.impute import SimpleImputer

from helper import split_data

def perform_rfecv(X_train, y_train):

    # Initialize the XGBoost model
    # Set verbosity to 0 to suppress output during RFE's many iterations
    xgb_estimator = XGBClassifier(
        objective='binary:logistic',
        use_label_encoder=False,
        eval_metric='aucpr', # Use PR AUC, as a proxy for F2
        n_estimators=200,    # Use a relatively small number of trees for speed
        random_state=42,
        verbosity=0
    )

    # RFECV Configuration

    # Cross-Validation Strategy (crucial for imbalanced data)
    cv_folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    rfecv_selector = RFECV(
        estimator= xgb_estimator,
        step=0.1,
        cv=cv_folds,
        scoring='f1',       # Use F1 or F2 score for imbalanced data
        min_features_to_select=5,
        n_jobs=-1           # Use all cores for speed
    )

    rfecv_selector.fit(X_train, y_train)

    # The optimal number of features is determined automatically:
    optimal_num_features = rfecv_selector.n_features_

    print(f"Optimal number of features found by RFECV: {optimal_num_features}")

    # Get the final selected features
    final_selected_features = X_train.columns[rfecv_selector.support_]

    return final_selected_features

def feature_selection_main(df, target_col):
    print("\nBeginning Feature Selection:\n")
    # Split the data
    X_train, X_test, y_train, y_test = split_data(df, 
                                                target_col= target_col, 
                                                test_size= 0.2, 
                                                random_state=42)

    # Instantiate the Imputer
    # We use median as it's robust to outliers created by your feature engineering.
    imputer = SimpleImputer(strategy='median')
    
    # Fit the Imputer ONLY on the training data and transform the training data
    X_train_imputed = imputer.fit_transform(X_train)
    
    # Convert the output back to a DataFrame to retain column names
    # This is necessary because fit_transform returns a NumPy array
    X_train_imputed_df = pd.DataFrame(
        X_train_imputed, 
        columns=X_train.columns, 
        index=X_train.index
    )

    # Get the selected features
    selected_features = perform_rfecv(X_train_imputed_df, y_train)
    print(f"Selected features: {selected_features}")

    df[selected_features].to_csv("data/feature_selected_creditcard.csv", index=False)

    print("Feature Selection Complete")

    return df[selected_features]


if __name__ == "__main__":
    df = pd.read_csv("data/feature_engineered_creditcard.csv")
    selected_features_df = feature_selection_main(df, 'class')
