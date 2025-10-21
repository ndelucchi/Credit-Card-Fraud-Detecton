import pickle
import pandas as pd

from sklearn.metrics import fbeta_score, make_scorer
from sklearn.model_selection import StratifiedKFold

from skopt import BayesSearchCV
from skopt.space import Real, Integer

from helper import open_pickle_file
from class_models import WeightTuningVotingClassifier

def create_ensemble(X, y, method:str):

    ## open pickle files
    tuned_cbc_model = open_pickle_file(f'models/best_tuned_catboostclassifier_{method}_model.pkl')
    tuned_etc_model = open_pickle_file(f'models/best_tuned_extratreesclassifier_{method}_model.pkl')
    tuned_hbc_model = open_pickle_file(f'models/best_tuned_histgradientboostingclassifier_{method}_model.pkl')
    tuned_lgbm_model = open_pickle_file(f'models/best_tuned_lgbmclassifier_{method}_model.pkl')
    tuned_lr_model = open_pickle_file(f'models/best_tuned_logisticregression_{method}_model.pkl')
    tuned_xgb_model = open_pickle_file(f'models/best_tuned_xgbclassifier_{method}_model.pkl')

    estimators = [
        ('lr', tuned_lr_model),
        ('etc', tuned_etc_model),
        ('hbc', tuned_hbc_model),
        ('cbc', tuned_cbc_model),
        ('lgbm', tuned_lgbm_model),
        ('xgb', tuned_xgb_model)
    ]
    
    ensemble = WeightTuningVotingClassifier(base_estimators=estimators)

    # ensemble = VotingClassifier(estimators=estimators,
    #                                 voting='soft', # Use soft voting
    #                             )
    ## Soft voting takes the class with the highest average probability as the final prediction. 
    ## This smooths out noise and often provides better generalization than hard voting.

    return ensemble, estimators

def tune_voting_weights(ensemble, estimators, X, y, verbose=True):
    """
    Tune the weights of the VotingClassifier using BayesSearchCV.

    Parameters
    ----------
    ensemble : VotingClassifier
        The VotingClassifier object to tune the weights for.
    estimators : list of tuples
        A list of tuples containing the estimator name and the estimator object.
    X_train : array-like
        The training feature data.
    y_train : array-like
        The training target data.
    verbose : bool, optional
        If True, print the best parameters found and the corresponding corresponding score.

    Returns
    -------
    best_estimator_ : VotingClassifier
        The VotingClassifier object with the best tuned weights.

    Notes
    -----
    The weights are tuned using BayesSearchCV, a Bayesian optimization algorithm.
    The weights are searched in a dynamic search space, where the bounds are [1, 5].
    The F2-scorer is used as the evaluation metric for the tuning process.
    """
    num_estimators = len(estimators)
    print(f"\nStarting BayesSearchCV to tune {num_estimators} voting weights...")
    
    # # Define the search space for the weights
    # weights_param_grid = {'weights': [(Integer(1, 5) for _ in range(num_estimators))]}
    
    # Define the search space using the fully namespaced parameter names
    # This targets the individual w0, w1, etc., parameters exposed by the custom wrapper.
    estimator_name = 'weighttuningvotingclassifier' 
    weights_param_grid = {}
    
    for i in range(num_estimators):
        # We explicitly create a list/tuple of search space objects instead of a generator.
        weights_param_grid[f'{estimator_name}__w{i}'] = Integer(1, 5) 

    # Define the F2-scorer and CV strategy
    f2_scorer = make_scorer(fbeta_score, beta=2, average='binary', pos_label=1)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # Initialize BayesSearchCV focused only on the custom wrapper's w* parameters
    bayes_search = BayesSearchCV(
        estimator= ensemble,
        search_spaces= weights_param_grid, 
        n_iter= 50,
        scoring= f2_scorer,
        cv= skf,
        verbose= 1,
        random_state= 42,
        n_jobs= 1 
    )
    
    # Execute the search
    bayes_search.fit(X.values, y.values.reshape(-1))

    if verbose:
        print("\n--- Voting Weight Tuning Results ---")
        print("Best Mean F2-Score found:", bayes_search.best_score_)
    
    # Extract the tuned weights from the best parameters
    # The best_params_ dictionary will contain keys like 'weights_0', 'weights_1', etc.
    best_weights = [
        bayes_search.best_params_[f'{estimator_name}__w{i}']
        for i in range(num_estimators)
    ]
    
    if verbose:
        # Print the best weights
        print(f"Best parameters (weights) found: {best_weights}")
    
    return bayes_search.best_estimator_

def ensemble_main(X, y, balancing_method = 'weights'):
    """
    Creates an ensemble model using the given balancing method and tunes the voting weights.
    
    Parameters
    ----------
    balancing_method : str, optional
        The balancing method to use, either 'weights' or 'resample'. Default is 'weights'.
    
    Returns
    -------
    tuned_ensemble : VotingClassifier
        The tuned ensemble model object.
    """

    # Create the ensemble
    ensemble, estimators = create_ensemble(X, y, method= balancing_method)
    
    # Tune the voting weights (different from class/sample weights)
    tuned_ensemble = tune_voting_weights(ensemble, estimators, X, y, verbose=True)

    # Save the tuned ensemble model
    filename = f'models/best_tuned_votingclassifier_{balancing_method}_model.pkl'
    with open(filename, 'wb') as file:
        pickle.dump(tuned_ensemble, file)

    print('Ensemble Model Complete! Look at model comaparison results .CSVs for results.')

if __name__ == "__main__":
    X_train = pd.read_csv('data/X_train.csv')
    y_train = pd.read_csv('data/y_train.csv')

    ensemble_main(X_train, y_train, balancing_method = 'weights') #4-5 hours to run
    # --- Voting Weight Tuning Results ---
    # Best Mean F2-Score found: 0.8399977767568817
    # Best parameters (weights) found: [5, 5, 1, 3, 3, 5]

    ensemble_main(X_train, y_train, balancing_method = 'resample') #12-13hours to run
    # --- Voting Weight Tuning Results ---
    # Best Mean F2-Score found: 0.8436416866266455
    # Best parameters (weights) found: [5, 5, 1, 1, 1, 1]
    pass