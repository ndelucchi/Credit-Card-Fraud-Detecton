import os
import time
import pickle
import pandas as pd
import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (ExtraTreesClassifier,
                            HistGradientBoostingClassifier, 
                            )
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier

from imblearn.pipeline import Pipeline
from imblearn.combine import SMOTETomek

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import MinMaxScaler
from sklearn.utils.class_weight import compute_class_weight, compute_sample_weight
from sklearn.metrics import (f1_score, fbeta_score, balanced_accuracy_score,
                            matthews_corrcoef, roc_auc_score,
                            average_precision_score, confusion_matrix)

def load_data_csv(file_path):
    """
    Load data from a CSV file.

    Parameters
    ----------
    file_path : str
        Path to the CSV file.

    Returns
    -------
    pd.DataFrame
        Loaded data as a pandas DataFrame.
    """
    return pd.read_csv(file_path)

def get_training_data():
    X_train = pd.read_csv('data/X_train.csv')
    y_train = pd.read_csv('data/y_train.csv')
    return X_train, y_train

def get_testing_data():
    X_test = pd.read_csv('data/X_test.csv')
    y_test = pd.read_csv('data/y_test.csv')
    return X_test, y_test

def clean_column_names(df):
    """
    Force lowercase column names for a given DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame to clean the column names for.

    Returns
    -------
    pd.DataFrame
        DataFrame with lowercase column names.
    """
        ## force lowercase column names
    df.columns = [column.lower() for column in df.columns]
    return df

def split_data(data, target_col='class', test_size=0.2, random_state=42):
    """
    Split data into training and testing sets.

    Parameters
    ----------
    data : pd.DataFrame
        DataFrame to split.
    test_size : float, optional
        Proportion of the data to include in the test set. Default is 0.2.
    random_state : int, optional
        Random seed for reproducibility. Default is 42.

    Returns
    -------
    X_train : pd.DataFrame
        Training features.
    X_test : pd.DataFrame
        Testing features.
    y_train : pd.Series
        Training labels.
    y_test : pd.Series
        Testing labels.
    """
    X = data.drop(target_col, axis=1)
    y = data[target_col]

    X_train, X_test, y_train, y_test = train_test_split(X, y, 
                                                        test_size=0.2, 
                                                        stratify=y, 
                                                        random_state=42)

    return X_train, X_test, y_train, y_test

def get_class_weights(y, max_weight_ratio=10):
    """
    Estimate class weights for unbalanced datasets.

    Parameters
    ----------
    y : pd.Series
        Target variable for which to estimate the class weights.
    max_weight_ratio : int, optional
        Maximum allowed weight ratio between the minority and majority class.
        Defaults to 10.

    Returns
    -------
    np.ndarray
        Array containing the estimated class weights.

    Notes
    -----
    This function first estimates the class weights using the balanced class weight
    method. If the maximum weight ratio between the minority and majority class
    exceeds the specified threshold, the weights are capped at the maximum allowed
    ratio. Otherwise, the original class weights are returned.
    """
    # Safely converts any input (Pandas Series, NumPy array slice) 
    # into a flat NumPy array.
    y_fixed = np.array(y).ravel()
    
    # Explicitly define the target classes as integers for consistency
    TARGET_CLASSES = np.array([0, 1], dtype=np.int64)
    
    # Calculate initial balanced weights
    initial_weights = compute_class_weight(
        class_weight='balanced', 
        classes=TARGET_CLASSES, 
        y=y_fixed
    )
    
    class_weight_dict = dict(zip(TARGET_CLASSES, initial_weights))
    
    # Apply Weight Capping (Fraud class is 1)
    weight_0 = class_weight_dict.get(0, 1.0)
    weight_1 = class_weight_dict.get(1, 1.0)
    
    if weight_1 / weight_0 > max_weight_ratio:
        weight_1 = weight_0 * max_weight_ratio
    
    # return the final lookup array directly
    return np.array([weight_0, weight_1])

def get_sample_weights(y, max_weight_ratio:int=10):
    """
    Compute sample weights for unbalanced datasets.

    Parameters
    ----------
    y : array-like
        Target variable for which to estimate the sample weights.
    max_weight_ratio : int, optional
        Maximum allowed weight ratio between the minority and majority class.
        Defaults to 10.

    Returns
    -------
    np.ndarray
        Array containing the estimated sample weights.

    Notes
    -----
    This function first estimates the sample weights using the balanced sample weight
    method. If the maximum weight ratio between the minority and majority class
    exceeds the specified threshold, the weights are capped at the maximum allowed
    ratio. Otherwise, the original sample weights are returned.
    """
    # Compute sample weights
    # Estimate sample weights by class for unbalanced datasets.
    initial_sample_weights = compute_sample_weight('balanced', y)

    if max(initial_sample_weights) / min(initial_sample_weights) > max_weight_ratio:
        #print("Warning: Sample weight ratio is very high, we will cap the weights.")
        # Cap the sample weights
        sample_weights = np.clip(initial_sample_weights, 
                                a_min=None, 
                                a_max= initial_sample_weights.min()*max_weight_ratio)
    else:
        print("Sample weights are within acceptable range.")
        sample_weights = initial_sample_weights
    
    return sample_weights

def create_models_dict():
    """
    Create a dictionary of models for easy iteration.

    Returns a dictionary containing the models to evaluate, with the model name as
    the key and the model object as the value.

    Parameters
    ----------
    None

    Returns
    -------
    dict
        A dictionary containing the models to evaluate.
    """
    ## create a list of models to evaluate
    models = [
        LogisticRegression(random_state=42, max_iter=200),
        ExtraTreesClassifier(random_state=42),
        XGBClassifier(random_state=42),
        CatBoostClassifier(random_state=42),
        LGBMClassifier(random_state=42),
        HistGradientBoostingClassifier(random_state=42)
    ]
    ## create a dictionary of models for easy iteration
    models_dict = {model.__class__.__name__.lower(): model for model in models}

    return models_dict

def create_models_class_dict():
    """
    Create a dictionary of models for easy iteration.

    Returns a dictionary containing the models to evaluate, with the model name as
    the key and the model object as the value.

    Parameters
    ----------
    None

    Returns
    -------
    dict
        A dictionary containing the models to evaluate.
    """
    ## create a list of models to evaluate
    models = {
        'logisticregression': LogisticRegression,
        'extratreesclassifier': ExtraTreesClassifier,
        'xgbclassifier': XGBClassifier,
        'catboostclassifier': CatBoostClassifier,
        'lgbmclassifier': LGBMClassifier,
        'histgradientboostingclassifier': HistGradientBoostingClassifier
    }

    return models

def find_optimal_f2_threshold(y_true, y_probas, threshold_range=np.arange(0.01, 1.0, 0.01)):
    """
    Finds the optimal probability threshold to maximize the F2 score.
    
    Args:
        y_true (np.array): Array of true binary labels.
        y_probas (np.array): Array of predicted probabilities for the positive class (1).
        threshold_range (np.array): A list of thresholds to test.
        
    Returns:
        tuple: (optimal F2 score, optimal threshold value)
    """
    
    best_f2_score = 0
    best_threshold = 0.5

    # Iterate through the range of thresholds
    for threshold in threshold_range:
        # Convert probabilities to binary predictions based on the current threshold
        y_pred = (y_probas >= threshold).astype(int)
        
        # Calculate the F2 score (beta=2)
        # We use average='binary' as this is a binary classification problem
        current_f2_score = fbeta_score(y_true, y_pred, beta=2, average='binary')
        
        # Check if the current score is better than the best found so far
        if current_f2_score > best_f2_score:
            best_f2_score = current_f2_score
            best_threshold = threshold
            
    return best_f2_score, best_threshold

def comprehensive_evaluation(y_true, y_pred, y_proba, print_report=False):
    
    """
    Evaluate model with multiple metrics.

    Parameters
    ----------
    y_true : array-like
        Target variable for which to evaluate the model.
    y_pred : array-like
        Predictions from the model.
    y_proba : array-like, optional
        Predicted probabilities from the model. If None, probability-based metrics are skipped.
    print_report : bool, optional
        Whether to print the comprehensive evaluation report. Defaults to False.

    Returns
    -------
    dict
        A dictionary containing the evaluation metrics.

    Notes
    -----
    This function computes the following metrics: F1 score, F2 score, balanced accuracy, MCC, precision, recall, specificity, ROC-AUC, and PR-AUC. If y_proba is None, the probability-based metrics are skipped. The evaluation report is printed if print_report is True.
    """

    ## initialize results dictionary
    results = {}
    # Basic metrics
    results['f1'] = f1_score(y_true, y_pred, labels=np.array([0, 1]), pos_label=1)
    results['f2'] = fbeta_score(y_true, y_pred, beta=2)
    results['balanced_accuracy'] = balanced_accuracy_score(y_true, y_pred)
    results['mcc'] = matthews_corrcoef(y_true, y_pred)
    # Probability-based metrics
    results['f2_best'], results['f2_thresh'] = find_optimal_f2_threshold(y_true, y_proba)
    results['roc_auc'] = roc_auc_score(y_true, y_proba)
    results['pr_auc'] = average_precision_score(y_true, y_proba)
    # Confusion matrix elements
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    results['precision'] = tp / (tp + fp) if (tp + fp) > 0 else 0
    results['recall'] = tp / (tp + fn) if (tp + fn) > 0 else 0
    results['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0

    if print_report:
        print("="*50)
        print("COMPREHENSIVE MODEL EVALUATION")
        print("="*50)
        print(f"F1 Score:           {results['f1']:.4f}")
        print(f"F2 Score:           {results['f2']:.4f}")
        print(f"Best F2 Score:      {results['f2_best']:.4f}")
        print(f"Best F2 Threshold:  {results['f2_thresh']:.4f}")
        print(f"Balanced Accuracy:  {results['balanced_accuracy']:.4f}")
        print(f"MCC:                {results['mcc']:.4f}")
        print(f"ROC-AUC:            {results['roc_auc']:.4f}")
        print(f"PR-AUC:             {results['pr_auc']:.4f}")
        print(f"\nPrecision:          {results['precision']:.4f}")
        print(f"Recall:             {results['recall']:.4f}")
        print(f"Specificity:        {results['specificity']:.4f}")
        print("="*50)
    
    return results

def cross_val_evaluate_model(model, model_name, X_train:pd.DataFrame, y_train:pd.Series, 
                            imbalance_method=None, n_splits=5, random_state=42, **model_kwargs):
    """
    Evaluate model with multiple metrics using cross-validation.

    Parameters
    ----------
    model : estimator
        Model to evaluate.
    model_name : str
        Name of the model to use in the output.
    X_train : pd.DataFrame
        Feature matrix to use for training.
    y_train : pd.Series
        Target variable to use for training.
    imbalance_method : str, optional
        Method to handle class imbalance. Can be 'weights' or 'resample'. Defaults to 'weights'.
    n_splits : int, optional
        Number of folds for cross-validation. Defaults to 5.
    random_state : int, optional
        Random seed for cross-validation. Defaults to 42.
    **model_kwargs : dict, optional
        Additional keyword arguments to pass to model.

    Returns
    -------
    pd.DataFrame
        Dataframe containing the aggregated results of the cross-validation evaluation.

    Notes
    -----
    This function computes the following metrics: F1 score, F2 score, balanced accuracy, MCC, precision, recall, specificity, ROC-AUC, and PR-AUC. If y_proba is None, the probability-based metrics are skipped. The evaluation report is printed if print_report is True.
    """

    ## initialize StratifiedKFold for cross-validation
    skf = StratifiedKFold(n_splits= n_splits, shuffle= True, random_state= random_state)
    ## initialize aggregated results dictionary
    aggregated_results = {}

    for fold, (train_index, val_index) in enumerate(skf.split(X_train, y_train)):
        print(f"Training fold {fold + 1}/{n_splits} for model {model_name}...")
        X_fold_train, X_fold_val = X_train.iloc[train_index], X_train.iloc[val_index]
        y_fold_train, y_fold_val = y_train.iloc[train_index], y_train.iloc[val_index]

        start_time = time.time()

        if imbalance_method == 'resample':
            pipeline = Pipeline(steps=[
                ('scaler', MinMaxScaler()), # 1. Scale the current training fold
                ('sampler', SMOTETomek(random_state=42)), # 2. Resample the scaled data
                (f'{model_name}', model) # 3. Train the model
            ])
            fit_pipeline = pipeline.fit(X_fold_train.values, y_fold_train.values.reshape(-1))

        elif imbalance_method == 'weights':
            class_weights = get_class_weights(y_fold_train, max_weight_ratio=10)
            sample_weights = get_sample_weights(y_fold_train, max_weight_ratio=10)

            pipeline = Pipeline(steps=[
                ('scaler', MinMaxScaler()), # 1. Scale the current training fold
                (f'{model_name}', model) # 2. Train the model
            ])
            
            # Get the name of the last step in the pipeline (which is the model)
            model_step_name = pipeline.steps[-1][0] # This gets the string name of the final step
            model_kwargs = {f'{model_step_name}__sample_weight': sample_weights}
            fit_pipeline = pipeline.fit(X_fold_train.values, y_fold_train.values.reshape(-1), 
                                        **model_kwargs)

        ## record training time
        end_time = time.time()
        training_time = end_time - start_time
        print(f"Training time for fold {fold + 1}: {training_time:.2f} seconds")

        ## make predictions
        y_fold_pred = fit_pipeline.predict(X_fold_val.values)
        ## get probabilities
        y_proba = model.predict_proba(X_fold_val.values)[:, 1]

        ## compute evaluation metrics
        results = comprehensive_evaluation(y_fold_val, y_fold_pred, y_proba)
        results['model'] = model_name
        results['fold'] = fold + 1
        results['training_time_seconds'] = training_time

        for key, value in results.items():
            if key not in aggregated_results:
                aggregated_results[key] = []
            aggregated_results[key].append(value)

    ## Convert aggregated results to DataFrame and compute mean across folds
    agg_results_df = pd.DataFrame(aggregated_results)
    agg_results_mean_df = agg_results_df.mean(numeric_only=True).to_frame().T.assign(fold='mean', model=model_name)
    agg_results_df = pd.concat([agg_results_df, agg_results_mean_df], ignore_index=True)
    agg_results_df = agg_results_df[['model','fold','f1','f2','balanced_accuracy',
                                    'mcc','roc_auc', 'pr_auc','precision', 'recall', 
                                    'specificity','training_time_seconds']]
    return agg_results_df

def open_pickle_file(file_path):
    """
    Opens a pickle file and returns the loaded data.

    Parameters
    ----------
    file_path : str
        The path to the pickle file to be opened.

    Returns
    -------
    loaded_data : object
        The object loaded from the pickle file.

    Raises
    ------
    FileNotFoundError
        If the file at the specified path is not found.
    Exception
        If an error occurs while loading the pickle file.
    """
    try:
        # Open the file in read-binary mode ('rb')
        with open(file_path, 'rb') as file:
            # Load the pickled data from the file
            loaded_data = pickle.load(file)
        
        return loaded_data
    
    except FileNotFoundError:
        print(f"Error: The file '{file_path}' was not found.")
    except Exception as e:
        print(f"An error occurred while loading the pickle file: {e}")

def get_model_file_names(contains):
    """
    Returns a list of file names in the 'models' directory that contain the given string.

    Parameters
    ----------
    contains : str
        The string to search for in the file names.

    Returns
    -------
    list
        A list of file names.
    """
    path = 'models'
    dir_list = os.listdir(path)
    dir_list = [file for file in dir_list if contains in file]
    print("Files and directories in '", path, "' :")
    # prints all files
    print(dir_list)
    return dir_list
