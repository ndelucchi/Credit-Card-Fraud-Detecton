import pandas as pd

from sklearn.ensemble import IsolationForest

from helper import get_training_data, cross_val_evaluate_model

def model_selection_if_main(X_train, y_train):

    weights_bool = False
    resample_bool = False

    models_dict = {'isolationforest' : IsolationForest(random_state=42)}

    ## initialize an empty DataFrame to store aggregated results
    agg_results_df = pd.DataFrame()

    for name in models_dict.keys():
        print(f"/nEvaluating model: {name}/n")
        model = models_dict[name]
        results_df = cross_val_evaluate_model(model, name, X_train, y_train)

        ## assign weights and resampling metadata
        results_df['used_weights'] = weights_bool
        results_df['used_resampling'] = resample_bool

        ## append results
        agg_results_df = pd.concat([agg_results_df, results_df], ignore_index=True)
        
        filename = f'model_selection_results_IsolationForest.csv'
        agg_results_df.to_csv(f'results/{filename}', index=False)

    return agg_results_df

if __name__ == "__main__":
    X_train, y_train = get_training_data()

    model_selection_if_main(X_train, y_train)

    print('Model Selection Isolaton Forest Complete! Look at model comaparison results .CSVs for results.')