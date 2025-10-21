import pickle
import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import make_scorer, fbeta_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler

from skopt import BayesSearchCV

from imblearn.pipeline import Pipeline as ImbPipeline 
from imblearn.combine import SMOTETomek
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import TomekLinks

from helper import get_training_data, create_models_dict, create_models_class_dict
from wrapper_class_weight_model import UniversalWeightedClassifierWrapper

lr_param_grid = {
    # LogisticRegression Parameters
    'logisticregression__penalty': ['l2', 'none'], # L1 or L2 penalty
    'logisticregression__max_iter': [200, 400, 800], # Maximum number of iterations
    'logisticregression__C': [0.001, 0.01, 0.1, 1, 10, 100], # Inverse of regularization strength
    'logisticregression__solver': ['lbfgs'], # Algorithm to use in the optimization problem
}

hgb_param_grid = {
    # HistGradientBoostingClassifier Parameters
    'histgradientboostingclassifier__learning_rate': [0.01, 0.05, 0.1, 1], # Learning rate
    'histgradientboostingclassifier__max_depth': [3, 5, 7], # Maximum depth of the tree
    'histgradientboostingclassifier__l2_regularization': [0.01, 0.1, 1], # L2 regularization
    'histgradientboostingclassifier__max_iter': [200, 400, 800], # Maximum number of iterations
}

etc_param_grid = {
    # ExtraTreesClassifier Parameters
    'extratreesclassifier__n_estimators': [200, 400, 800], # Number of trees
    'extratreesclassifier__max_depth': [20, 40, None],   # Max depth (None means unlimited)
    'extratreesclassifier__max_features': ['sqrt', 0.5, 0.7], # Number of features to consider when looking for the best split
}

xgbc_param_grid = {
    # XGBClassifier Parameters
    'xgbclassifier__n_estimators': [200, 400, 800], # Number of trees
    'xgbclassifier__max_depth': [3, 5, 7], # Maximum depth of the tree
    'xgbclassifier__gamma': [0.1, 0.5, 1], # Minimum loss reduction required to make a further partition
    'xgbclassifier__subsample': [0.5, 0.7, 0.9], # Subsample ratio of the training data
    'xgbclassifier__colsample_bytree': [0.5, 0.7, 0.9], # Subsample ratio of columns when constructing each tree
    'xgbclassifier__learning_rate': [0.01, 0.1, 1], # Learning rate
}

cat_param_grid = {
    # CatBoostClassifier Parameters
    'catboostclassifier__learning_rate': [0.01, 0.05, 0.1, 1], # Learning rate
    'catboostclassifier__depth': [3, 5, 7], # Maximum depth of the tree
    'catboostclassifier__l2_leaf_reg': [0.01, 0.1, 1], # L2 regularization
    'catboostclassifier__iterations': [200, 400, 800], # Number of trees
}

lgbm_param_grid = {
    # LGBMClassifier Parameters
    'lgbmclassifier__learning_rate': [0.01, 0.05, 0.1, 1], # Learning rate
    'lgbmclassifier__num_leaves': [31, 63, 127], # Maximum number of leaves in one tree    
    'lgbmclassifier__min_child_samples': [10, 20, 30], # Minimum number of data points in a leaf
    'lgbmclassifier__n_estimators': [200, 400, 800], # Number of trees
}

param_grid_dict = {
    'logisticregression': lr_param_grid,
    'histgradientboostingclassifier': hgb_param_grid,
    'extratreesclassifier': etc_param_grid,
    'xgbclassifier': xgbc_param_grid,
    'catboostclassifier': cat_param_grid,
    'lgbmclassifier': lgbm_param_grid
}

def tune_model(X_train, y_train, model_name, models_dict, param_grid, balancing_method):
    """
    Tune the hyperparameters of a given model using BayesSearchCV.

    Parameters
    ----------
    X_train : array-like
        The training feature data.
    y_train : array-like
        The training target data.
    model_name : str
        The name of the model to tune, which should be a key in the models_dict.
    models_dict : dict
        A dictionary of model names to model objects.
    param_grid : dict
        A dictionary of parameter names to lists of possible values for the given model.
    balancing_method : str, optional
        The method to use for balancing the classes. Options are 'resample' and 'weights'.

    Returns
    -------
    best_tuned_resampled_pipeline : Pipeline
        The best-performing pipeline object with the tuned hyperparameters.

    Notes
    -----
    The hyperparameters are tuned using BayesSearchCV, a Bayesian optimization algorithm.
    The F2-scorer is used as the evaluation metric for the tuning process.
    """
    # Define the F2-scorer
    f2_scorer = make_scorer(fbeta_score, beta=2, average='binary', pos_label=1)

    # Initialize Stratified K-Fold for robust evaluation
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)   

    if balancing_method == 'resample':
        print('Using Synthetic Resampling...')
        # Define the SMOTETomek components
        smote_component = SMOTE(random_state=42)
        tomek_component = TomekLinks() # TomekLinks doesn't need much tuning
        # Define the SMOTETomek object, explicitly passing the components
        sampler_step = SMOTETomek(smote=smote_component, tomek=tomek_component, random_state=42)    

        # Define the pipeline steps with clear names
        pipeline = ImbPipeline(
            steps=[
                ('minmaxscaler', MinMaxScaler()),
                ('smotetomek', SMOTE(random_state=42)), # sampler_step),
                (model_name, models_dict[model_name])
            ]
        )
    elif balancing_method == 'weights':
        print('Using Class Weights...')
        model_to_tune = UniversalWeightedClassifierWrapper(model_class=models_dict[model_name], random_state=42)
        # Define the pipeline steps with clear names
        pipeline = Pipeline(
            steps=[
                ('minmaxscaler', MinMaxScaler()),
                (model_name, model_to_tune)
            ]
        )

    # Initialize Randomized Search
    bayes_search = BayesSearchCV(
        estimator= pipeline,  # The pipeline object
        search_spaces= param_grid, # The parameter search space
        n_iter= 20,   # The number of parameter settings that are sampled (tune this!)
        scoring= f2_scorer,  # The primary metric for selecting the best model
        cv= skf, # The Stratified K-Fold object
        verbose= 2,  # Higher verbosity gives more output during fitting
        random_state= 42,   # For reproducibility
        n_jobs= 1  # Use all available CPU cores for speed
    )

    print("Starting BayesSearchCV...")
    # Execute the search on the training data
    bayes_search.fit(X_train.values, y_train.values.reshape(-1))

    # Output the best results
    print("\nBest Mean F2-Score found:", bayes_search.best_score_)
    print("Best parameters found:", bayes_search.best_params_)

    # The best estimator (pipeline) is ready for test set evaluation
    best_tuned_resampled_pipeline = bayes_search.best_estimator_

    filename = f'models/best_tuned_{model_name}_{balancing_method}_model.pkl'
    with open(filename, 'wb') as file:
        pickle.dump(best_tuned_resampled_pipeline, file)

    return best_tuned_resampled_pipeline

def hyperparameter_tuning_main(X_train, y_train, balancing_method):
    """
    Perform hyperparameter tuning on a set of models using a given balancing method.

    Parameters
    ----------
    X_train : array-like
        The training feature data.
    y_train : array-like
        The training target data.
    balancing_method : str
        The balancing method to use, either 'resample' or 'weights'.

    Notes
    -----
    The hyperparameter tuning is performed using BayesSearchCV, a Bayesian optimization algorithm.
    The hyperparameters are searched in a dynamic search space, where the bounds are defined in the param_grid_dict.
    The F2-scorer is used as the evaluation metric for the tuning process.
    """

    # Create the dictionary of models or model classes
    if balancing_method == 'resample':
            models_dict = create_models_dict()
    elif balancing_method == 'weights':
        models_dict = create_models_class_dict()

    for model_name, model_class in models_dict.items():
        print(f'Tuning {model_name}...')
        # Get the parameter search space
        param_grid = param_grid_dict[model_name]
        # Tune the model
        tune_model(X_train, y_train, model_name, models_dict, 
                    param_grid = param_grid, balancing_method= balancing_method)


if __name__ == "__main__":
    X_train, y_train = get_training_data()

    hyperparameter_tuning_main(balancing_method= 'weights')