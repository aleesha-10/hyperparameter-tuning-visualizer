# visualization.py
# Responsible for plotting hyperparameter tuning results

import matplotlib.pyplot as plt
import streamlit as st


def plot_depth_vs_accuracy(results_df):
    """
    Plots Decision Tree depth vs training and test accuracy.
    """

    depths = results_df["max_depth"]
    train_acc = results_df["mean_train_accuracy"]
    test_acc = results_df["mean_test_accuracy"]

    plt.figure(figsize=(8, 5))
    plt.plot(depths, train_acc, marker="o", label="Training Accuracy")
    plt.plot(depths, test_acc, marker="o", label="Test Accuracy")

    plt.xlabel("Max Depth")
    plt.ylabel("Accuracy")
    plt.title("Decision Tree Depth vs Accuracy")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.show()
    
def plot_depth_vs_accuracy(grid_results, selected_depth=None):
    fig, ax = plt.subplots(figsize=(8,5))

    # Plot train and test accuracy
    ax.plot(grid_results["max_depth"], grid_results["mean_train_accuracy"], label="Train Accuracy", marker='o')
    ax.plot(grid_results["max_depth"], grid_results["mean_test_accuracy"], label="Test Accuracy", marker='o')

    # Highlight selected depth
    if selected_depth is not None:
        ax.axvline(selected_depth, color='red', linestyle='--', label=f"Selected Depth = {selected_depth}")

    # Optional: shade overfitting zone
    best_depth = grid_results["mean_test_accuracy"].idxmax()
    ax.axvspan(best_depth+1, grid_results["max_depth"].max(), color='grey', alpha=0.2, label='Overfitting Zone')

    ax.set_xlabel("Tree Depth")
    ax.set_ylabel("Accuracy")
    ax.set_title("Depth vs Accuracy")
    ax.legend()
    ax.grid(True)
    st.pyplot(fig)
    
    return fig  # return fig so it can be saved as PNG    


# Clean separation of visual logic

# Easy reuse in:

# notebooks

# Streamlit app

# Visually explains bias–variance tradeoff