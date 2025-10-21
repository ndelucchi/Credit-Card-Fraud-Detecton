from sklearn.ensemble import VotingClassifier
from sklearn.base import BaseEstimator, ClassifierMixin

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