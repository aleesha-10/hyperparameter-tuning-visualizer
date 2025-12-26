# main.py
# Comparing GridSearch vs RandomizedSearch

from data_loader import load_and_prepare_data
from gridsearch_analysis import run_gridsearch
from randomsearch_analysis import run_randomsearch

X_train, X_test, y_train, y_test = load_and_prepare_data()

# GridSearch
grid_results = run_gridsearch(X_train, y_train)
best_grid = grid_results.loc[grid_results["mean_test_accuracy"].idxmax()]

# RandomizedSearch
best_params, best_score, runtime = run_randomsearch(X_train, y_train)

print("GRID SEARCH BEST RESULT")
print(best_grid)

print("\nRANDOM SEARCH BEST RESULT")
print("Best Params:", best_params)
print("Best CV Accuracy:", best_score)
print("Runtime (seconds):", round(runtime, 2))
