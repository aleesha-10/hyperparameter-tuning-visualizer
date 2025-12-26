# model_utils.py
# Contains model training and evaluation logic

from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

from sklearn.tree import DecisionTreeClassifier

def train_decision_tree(
    X_train, y_train, X_test, y_test,
    max_depth=3,
    min_samples_split=2,
    min_samples_leaf=1,
    criterion="gini"
):
    clf = DecisionTreeClassifier(
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        criterion=criterion,
        random_state=42
    )
    clf.fit(X_train, y_train)
    return clf.score(X_test, y_test)



# Keeps training logic clean

# Keeps training logic clean

# Makes tuning experiments easy

# Will plug directly into Streamlit later

# Shows good software design principles