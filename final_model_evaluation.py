import pandas as pd
import numpy as np

from helper import get_testing_data, open_pickle_file, comprehensive_evaluation

from sklearn.ensemble import VotingClassifier
from sklearn.base import BaseEstimator, ClassifierMixin

#from class_models import WeightTuningVotingClassifier

class WeightTuningVotingClassifier(BaseEstimator, ClassifierMixin):
    """
    A wrapper around VotingClassifier to allow tuning of individual weights 
    (w0, w1, etc.) as independent parameters using BayesSearchCV.
    """
    def __init__(self, base_estimators, **kwargs):
        # base_estimators is the list of (name, pipeline) pairs
        self.base_estimators = base_estimators
        self.vc_estimator = VotingClassifier(
            estimators=base_estimators, 
            voting='soft', 
            n_jobs=1,
            verbose=False
        )
        self.num_estimators = len(base_estimators)
        
        # Initialize weight parameters that will be tuned by BayesSearchCV
        for i in range(self.num_estimators):
            # Expose 'w0', 'w1', etc., as attributes of the wrapper
            setattr(self, f'w{i}', kwargs.get(f'w{i}', 1)) # Default weight is 1

    def get_params(self, deep=True):
        params = super().get_params(deep=deep)
        
        # Add the weights w0, w1, etc., as tunable parameters
        for i in range(self.num_estimators):
            params[f'w{i}'] = getattr(self, f'w{i}')
            
        # Keep base_estimators to recreate the internal VC if needed
        # We use a different name to distinguish it from the VC's 'estimators' parameter
        params['base_estimators'] = self.base_estimators 
        return params

    def set_params(self, **params):
        weights = []
        params_to_pass_on = {}
        
        # Define the expected names (lowercase class name is how sk-learn/skopt sees it)
        WRAPPER_NAME = 'weighttuningvotingclassifier'
        PREFIX = f'{WRAPPER_NAME}__'
        
        for k, v in params.items():
            
            # FIX 1: Explicitly skip the bare estimator name (resolves previous ValueError)
            if k == WRAPPER_NAME:
                continue

            # FIX 2: Explicitly handle the wrapper's own 'base_estimators' parameter
            if k == 'base_estimators':
                self.base_estimators = v 
                continue

            # Check if it's a namespaced weight parameter (e.g., 'weighttuningvotingclassifier__w0')
            if k.startswith(PREFIX) and k[len(PREFIX):].startswith('w') and k[len(PREFIX)+1:].isdigit():
                idx = int(k[len(PREFIX) + 1:])
                if idx < self.num_estimators:
                    setattr(self, f'w{idx}', v)
                    continue 

            # Check if it's an un-namespaced weight parameter (e.g., 'w0')
            elif k.startswith('w') and k[1:].isdigit() and int(k[1:]) < self.num_estimators:
                setattr(self, k, v)
                continue 

            # All other parameters (e.g., sub-pipeline parameters) go to the internal VC
            params_to_pass_on[k] = v

        # Collect the current weights (sampled or default)
        for i in range(self.num_estimators):
            weights.append(getattr(self, f'w{i}'))

        # Set the actual weights on the internal VotingClassifier
        self.vc_estimator.set_params(weights=tuple(weights))
        
        # Pass remaining parameters (sub-pipeline parameters) to the internal VC
        if params_to_pass_on:
            self.vc_estimator.set_params(**params_to_pass_on)

        return self

    # These methods delegate the work to the internal VotingClassifier
    def fit(self, X, y, **fit_params):
        return self.vc_estimator.fit(X, y, **fit_params)

    def predict(self, X):
        return self.vc_estimator.predict(X)

    def predict_proba(self, X):
        return self.vc_estimator.predict_proba(X)

def final_model_evaluation_main(X_test, y_test, method:str):
    """
    Evaluate the final models using the test set.

    Parameters
    ----------
    X_test : pandas.DataFrame
        The test set features.
    y_test : pandas.Series
        The test set target variable.
    method : str
        The method used to tune the hyperparameters. Either 'weights' or 'resample'.

    Returns
    -------
    agg_results_df : pandas.DataFrame
        A DataFrame containing the evaluation results for each model. The DataFrame will have the following columns:
            - model: The name of the model.
            - f1: The F1-score for each model.
            - f2: The F2-score for each model.
            - balanced_accuracy: The balanced accuracy for each model.
            - mcc: The Matthew's correlation coefficient for each model.
            - roc_auc: The area under the receiver operating characteristic curve for each model.
            - prauc: The area under the precision-recall curve for each model.
            - precision: The precision for each model.
            - recall: The recall for each model.
            - specificity: The specificity for each model.
            - method: The method used to tune the hyperparameters. Either 'weights' or 'resample'.
    """

    print(f'\nEvaluating Final Models with {method} sampling...')

    ## open pickle files
    tuned_cbc_pipeline = open_pickle_file(f'models/best_tuned_catboostclassifier_{method}_model.pkl')
    tuned_etc_pipeline = open_pickle_file(f'models/best_tuned_extratreesclassifier_{method}_model.pkl')
    tuned_hbc_pipeline = open_pickle_file(f'models/best_tuned_histgradientboostingclassifier_{method}_model.pkl')
    tuned_lgbm_pipeline = open_pickle_file(f'models/best_tuned_lgbmclassifier_{method}_model.pkl')
    tuned_lr_pipeline = open_pickle_file(f'models/best_tuned_logisticregression_{method}_model.pkl')
    tuned_xgb_pipeline = open_pickle_file(f'models/best_tuned_xgbclassifier_{method}_model.pkl')
    tuned_vc_pipeline = open_pickle_file(f'models/best_tuned_votingclassifier_{method}_model.pkl')

    ## create a dictionary of tuned model pipelines
    tuned_pipelines = {'tuned_catboostclassifier':tuned_cbc_pipeline, 
                    'tuned_extratreesclassifier':tuned_etc_pipeline, 
                    'tuned_histgradientboostingclassifier':tuned_hbc_pipeline, 
                    'tuned_lgbmclassifier':tuned_lgbm_pipeline, 
                    'tuned_logisticregression':tuned_lr_pipeline, 
                    'tuned_xgbclassifier':tuned_xgb_pipeline, 
                    'tuned_votingclassifier':tuned_vc_pipeline
                    }

    aggregated_results = {}

    ## evaluate tuned models
    for model_name, model_pipeline in tuned_pipelines.items():
        print(model_name)
        # get y_pred and y_pred_proba
        y_pred = model_pipeline.predict(X_test.values)
        y_proba = model_pipeline.predict_proba(X_test.values)[:, 1]
        # get evaluation results
        results = comprehensive_evaluation(y_test.values.reshape(-1), y_pred, y_proba)
        results['model'] = model_name

        for key, value in results.items():
            if key not in aggregated_results:
                aggregated_results[key] = []
            aggregated_results[key].append(value)

    ## Convert aggregated results to DataFrame and compute mean across folds
    agg_results_df = pd.DataFrame(aggregated_results)
    agg_results_mean_df = agg_results_df.mean(numeric_only=True).to_frame().T.assign(fold='mean', model=model_name)
    agg_results_df = pd.concat([agg_results_df, agg_results_mean_df], ignore_index=True)
    agg_results_df = agg_results_df[['model','f1','f2','f2_best','f2_thresh',
                                    'balanced_accuracy','mcc','roc_auc', 
                                    'pr_auc','precision', 'recall', 
                                    'specificity']]
    
    if method == 'weights':
        agg_results_df['method'] = 'weights'
        filename = f'final_model_evaluation_results_weights.csv'
    elif method == 'resample':
        agg_results_df['method'] = 'resample'
        filename = f'final_model_evaluation_results_resample.csv'

    agg_results_df.to_csv(f'results/{filename}', index=False)

    return agg_results_df


if __name__ == "__main__":
    X_test, y_test = get_testing_data()

    agg_results_df = final_model_evaluation_main(X_test, y_test, 'weights')
    
    agg_results_df = final_model_evaluation_main(X_test, y_test, 'resample')

    print('\nFinal Model Evaluation Complete!\n')
