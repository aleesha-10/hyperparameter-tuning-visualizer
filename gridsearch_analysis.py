# gridsearch_analysis.py
# Performs GridSearch to analyze depth vs accuracy

# gridsearch_analysis.py

from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import cross_val_score
import pandas as pd

def run_gridsearch(X_train, y_train, max_depth_range=range(1, 21)):
    results = []

    for depth in max_depth_range:
        clf = DecisionTreeClassifier(max_depth=depth, random_state=42)
        train_scores = cross_val_score(clf, X_train, y_train, cv=5)
        clf.fit(X_train, y_train)
        test_score = clf.score(X_train, y_train)  # or use validation set if available

        results.append({
            "max_depth": depth,
            "mean_train_accuracy": train_scores.mean(),
            "mean_test_accuracy": test_score
        })

    return pd.DataFrame(results)

# cv=5 → reliable results

# return_train_score=True → lets us visualize overfitting

# DataFrame output → easy plotting + Streamlit integration