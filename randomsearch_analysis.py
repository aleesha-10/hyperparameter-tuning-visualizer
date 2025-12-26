# randomsearch_analysis.py
# Performs RandomizedSearch and compares with GridSearch

import pandas as pd
import time
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import RandomizedSearchCV


def run_randomsearch(X_train, y_train, n_iter=20):
    """
    Runs RandomizedSearch on Decision Tree hyperparameters
    and returns results and runtime.
    """

    param_dist = {
        "max_depth": list(range(1, 30)),
        "min_samples_split": list(range(2, 20))
    }

    model = DecisionTreeClassifier(random_state=42)

    random_search = RandomizedSearchCV(
        estimator=model,
        param_distributions=param_dist,
        n_iter=n_iter,
        scoring="accuracy",
        cv=5,
        random_state=42
    )

    start_time = time.time()
    random_search.fit(X_train, y_train)
    runtime = time.time() - start_time

    best_params = random_search.best_params_
    best_score = random_search.best_score_

    return best_params, best_score, runtime


# Introduces time comparison

# Uses multiple hyperparameters

# Mimics real-world ML pipelines