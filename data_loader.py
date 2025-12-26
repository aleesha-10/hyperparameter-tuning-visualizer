# data_loader.py
# Responsible for loading and preprocessing the dataset

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_and_prepare_data(test_size=0.2, random_state=42):
    """
    Loads the Breast Cancer dataset, splits it,
    and applies feature scaling.

    Returns:
        X_train, X_test, y_train, y_test
    """

    # Load dataset
    data = load_breast_cancer()
    X = data.data
    y = data.target

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )

    # Feature scaling
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    return X_train, X_test, y_train, y_test
