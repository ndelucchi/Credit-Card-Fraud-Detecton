import pandas as pd

from helper import get_training_data, create_models_dict, cross_val_evaluate_model

def model_selection_main(X_train, y_train, imbalance_method):
    """
    Evaluate multiple models using cross-validation and either weighted or resampled data.

    Parameters
    ----------
    X_train : pandas.DataFrame
        The training set features.
    y_train : pandas.Series
        The training set target variable.
    imbalance_method : str
        The method used to handle class imbalance. Either 'weights' or 'resample'.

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
            - used_weights: A boolean indicating whether weighted samples were used.
            - used_resampling: A boolean indicating whether resampled data was used.
    """
    print(f'\nRunning Model Selection using {imbalance_method} Method\n')

    if imbalance_method == 'weights':
            weights_bool = True
            resample_bool = False
    elif imbalance_method == 'resample':
        weights_bool = False
        resample_bool = True
    else:
        weights_bool = False
        resample_bool = False

    models_dict = create_models_dict()

    ## initialize an empty DataFrame to store aggregated results
    agg_results_df = pd.DataFrame()

    for name in models_dict.keys():
        print(f"/nEvaluating model: {name}/n")
        model = models_dict[name]
        results_df = cross_val_evaluate_model(model, name, X_train, y_train, 
                                            imbalance_method= imbalance_method
                                            )

        ## assign weights and resampling metadata
        results_df['used_weights'] = weights_bool
        results_df['used_resampling'] = resample_bool

        ## append results
        agg_results_df = pd.concat([agg_results_df, results_df], ignore_index=True)
        
        if imbalance_method == 'weights':
            filename = f'model_selection_results_weights.csv'
        elif imbalance_method == 'resample':
            filename = f'model_selection_results_resample.csv'
        agg_results_df.to_csv(f'results/{filename}', index=False)

    print('Model Selection Complete! Look at model selection results .CSVs for results.')

    return agg_results_df

if __name__ == "__main__":
    X_train, y_train = get_training_data()

    # Run model selection for both 'weights'
    model_selection_main(X_train, y_train, imbalance_method='weights')
    ## takes a few minutes to run

    # Run model selection for both 'resample'
    model_selection_main(X_train, y_train, imbalance_method='resample')
    ## takes a while to run (60sec x 5 folds x 7 models = 35min?) due to the upsampling

    print('Model Selection Complete! Look at model comaparison results .CSVs for results.')