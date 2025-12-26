# app.py
# Streamlit interactive hyperparameter tuning app

import streamlit as st
import pandas as pd
from data_loader import load_and_prepare_data
from model_utils import train_decision_tree
from gridsearch_analysis import run_gridsearch
from randomsearch_analysis import run_randomsearch
from visualizations import plot_depth_vs_accuracy

# -----------------------------
# Page title
# -----------------------------
st.title("Hyperparameter Tuning Visualizer")
st.write("""
Interactive tool to explore how Decision Tree hyperparameters affect accuracy.
""")

# -----------------------------
# Load data
# -----------------------------
X_train, X_test, y_train, y_test = load_and_prepare_data()


# -----------------------------
# Sidebar: User selects hyperparameters
# -----------------------------
max_depth = st.sidebar.slider("Select Tree Depth", 1, 20, 3)
min_samples_split = st.sidebar.slider("Min Samples Split", 2, 20, 2)
min_samples_leaf = st.sidebar.slider("Min Samples Leaf", 1, 10, 1)
criterion = st.sidebar.selectbox("Criterion", ["gini", "entropy"])

run_grid = st.sidebar.checkbox("Run GridSearch", value=True)
run_random = st.sidebar.checkbox("Run RandomizedSearch", value=False)
# -----------------------------
# GridSearch Analysis
# -----------------------------
if run_grid:
    st.subheader("GridSearch Analysis")
    grid_results = run_gridsearch(X_train, y_train, max_depth_range=range(1, max_depth+1))
    st.write("GridSearch Results (showing first 5 rows):")
    st.dataframe(grid_results.head())

    st.subheader("Depth vs Accuracy Plot:")
    fig = plot_depth_vs_accuracy(grid_results, selected_depth=max_depth)

    # Export buttons
    st.download_button(
        label="Download GridSearch Results as CSV",
        data=grid_results.to_csv(index=False),
        file_name="gridsearch_results.csv",
        mime="text/csv"
    )
    from io import BytesIO
    buf = BytesIO()
    fig.savefig(buf, format="png")
    st.download_button(
        label="Download Depth vs Accuracy Plot",
        data=buf,
        file_name="depth_vs_accuracy.png",
        mime="image/png"
    )

    best_grid = grid_results.loc[grid_results["mean_test_accuracy"].idxmax()]
    st.write("Best depth based on GridSearch:")
    st.write(best_grid)


# -----------------------------
# Show current hyperparameters
# -----------------------------
current_hyperparams = {
    "max_depth": max_depth,
    "min_samples_split": min_samples_split,
    "min_samples_leaf": min_samples_leaf,
    "criterion": criterion
}
st.subheader("Current Hyperparameters in Use")
st.json(current_hyperparams)

# -----------------------------
# Train baseline model with selected hyperparameters
# -----------------------------
st.subheader("Baseline Model Accuracy")
baseline_acc = train_decision_tree(
    X_train, y_train, X_test, y_test,
    max_depth=max_depth,
    min_samples_split=min_samples_split,
    min_samples_leaf=min_samples_leaf,
    criterion=criterion
)
st.write(f"Decision Tree Accuracy (depth={max_depth}): {baseline_acc:.3f}")

# -----------------------------
# Run GridSearch
# -----------------------------
if run_grid:
    st.subheader("GridSearch Analysis")
    # pass the slider value to limit max_depth
    grid_results = run_gridsearch(X_train, y_train, max_depth_range=range(1, max_depth+1))
    st.write("GridSearch Results (showing first 5 rows):")
    st.dataframe(grid_results.head())

    st.write("Depth vs Accuracy Plot:")
    plot_depth_vs_accuracy(grid_results)

    best_grid = grid_results.loc[grid_results["mean_test_accuracy"].idxmax()]
    st.write("Best depth based on GridSearch:")
    st.write(best_grid)


# -----------------------------
# Run RandomizedSearch
# -----------------------------
if run_random:
    st.subheader("RandomizedSearch Analysis")
    best_params, best_score, runtime = run_randomsearch(X_train, y_train)
    st.write("Best Parameters:", best_params)
    st.write(f"Best CV Accuracy: {best_score:.3f}")
    st.write(f"Runtime: {runtime:.2f} seconds")
