from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor

OUTPUT_DIR = Path(__file__).resolve().parent


def compute_metrics(y_true, y_pred):
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "MSE": mean_squared_error(y_true, y_pred),
        "R2": r2_score(y_true, y_pred),
    }


def build_mlp(hidden_layer_sizes):
    return MLPRegressor(
        hidden_layer_sizes=hidden_layer_sizes,
        activation="relu",
        max_iter=5000,
        early_stopping=False,
        random_state=42,
    )


def main():
    # Step 1: Build the small chemistry dataset
    df = pd.DataFrame(
        [
            {"Compound": "Methane", "MW": 16, "Boiling Point": -161},
            {"Compound": "Water", "MW": 18, "Boiling Point": 100},
            {"Compound": "Propane", "MW": 44, "Boiling Point": -42},
            {"Compound": "Ethanol", "MW": 46, "Boiling Point": 78},
            {"Compound": "Formic Acid", "MW": 46, "Boiling Point": 101},
            {"Compound": "Acetic Acid", "MW": 60, "Boiling Point": 118},
            {"Compound": "Butane", "MW": 58, "Boiling Point": -1},
            {"Compound": "Acetone", "MW": 58, "Boiling Point": 56},
            {"Compound": "Benzene", "MW": 78, "Boiling Point": 80},
            {"Compound": "Toluene", "MW": 92, "Boiling Point": 111},
            {"Compound": "Octane", "MW": 114, "Boiling Point": 125},
        ]
    )

    X = df[["MW"]]
    y = df["Boiling Point"]

    print("--- Step 1: Chemistry Dataset ---")
    print(df.to_string(index=False))

    # Step 2: Train Linear Regression, calculate metrics, and save/show plots
    lr = LinearRegression().fit(X, y)
    lr_preds = lr.predict(X)
    lr_metrics = compute_metrics(y, lr_preds)
    residuals = y - lr_preds

    print("\n--- Step 2: Linear Regression Metrics ---")
    print(f"MAE: {lr_metrics['MAE']:.4f} | MSE: {lr_metrics['MSE']:.4f} | R2: {lr_metrics['R2']:.4f}")

    mw_smooth = np.linspace(X["MW"].min(), X["MW"].max(), 200).reshape(-1, 1)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(X["MW"], y, color="tab:blue", label="Actual Compounds")
    ax.plot(mw_smooth, lr.predict(mw_smooth), color="tab:red", label="Linear Regression Line")
    for _, row in df.iterrows():
        ax.annotate(row["Compound"], (row["MW"], row["Boiling Point"]), fontsize=8, xytext=(4, 4), textcoords="offset points")
    ax.set_xlabel("Molecular Weight (MW)")
    ax.set_ylabel("Boiling Point (°C)")
    ax.set_title("Step 2: Linear Regression Fit on Boiling Points")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "step2_linear_regression_fit.png", dpi=200)
    plt.show()
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(lr_preds, residuals, color="tab:purple", label="Residuals (Actual - Predicted)")
    ax.axhline(0, color="black", linestyle="--", linewidth=1)
    ax.set_xlabel("Predicted Boiling Point (°C)")
    ax.set_ylabel("Residual (°C)")
    ax.set_title("Step 2: Linear Regression Residuals")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "step2_linear_regression_residuals.png", dpi=200)
    plt.show()
    plt.close(fig)

    # Step 3: Train Neural Network (two hidden layers of 10 ReLU neurons, 5000 epochs, no early stopping)
    mlp_2x10 = build_mlp((10, 10)).fit(X, y)
    mlp_preds = mlp_2x10.predict(X)
    mlp_metrics = compute_metrics(y, mlp_preds)

    # Step 4: Remove one compound (Butane), retrain both models, predict, and plot error
    held_out_name = "Butane"
    train_subset = df[df["Compound"] != held_out_name]
    held_out_row = df[df["Compound"] == held_out_name].iloc[0]

    X_train_sub = train_subset[["MW"]]
    y_train_sub = train_subset["Boiling Point"]
    X_held_out = pd.DataFrame([{"MW": held_out_row["MW"]}])
    actual_held_out = float(held_out_row["Boiling Point"])

    lr_sub = LinearRegression().fit(X_train_sub, y_train_sub)
    mlp_sub = build_mlp((10, 10)).fit(X_train_sub, y_train_sub)

    lr_held_out_pred = float(lr_sub.predict(X_held_out)[0])
    mlp_held_out_pred = float(mlp_sub.predict(X_held_out)[0])

    print(f"\n--- Step 4: Generalization Test on {held_out_name} (MW={held_out_row['MW']}) ---")
    print(f"Actual BP: {actual_held_out:.2f} °C")
    print(f"Linear Regression Pred: {lr_held_out_pred:.2f} °C | Error (Pred - Actual): {lr_held_out_pred - actual_held_out:+.2f} °C")
    print(f"Neural Network Pred:    {mlp_held_out_pred:.2f} °C | Error (Pred - Actual): {mlp_held_out_pred - actual_held_out:+.2f} °C")

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(
        ["Actual", "Linear Regression", "Neural Net (10, 10)"],
        [actual_held_out, lr_held_out_pred, mlp_held_out_pred],
        color=["tab:green", "tab:red", "tab:blue"],
    )
    ax.set_ylabel("Boiling Point (°C)")
    ax.set_title(f"Step 4: {held_out_name} Actual vs. Predicted Boiling Point")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "step4_butane_generalization.png", dpi=200)
    plt.show()
    plt.close(fig)

    # Step 5: Compare Linear Regression and Neural Network together + plot ReLU on inputs
    print("\n--- Step 5: Model Comparison (Full Dataset) ---")
    print(f"Linear Regression -> MAE: {lr_metrics['MAE']:.4f}, MSE: {lr_metrics['MSE']:.4f}, R2: {lr_metrics['R2']:.4f}")
    print(f"MLP (10, 10)      -> MAE: {mlp_metrics['MAE']:.4f}, MSE: {mlp_metrics['MSE']:.4f}, R2: {mlp_metrics['R2']:.4f}")
    print(f"MLP actual training epochs (n_iter_): {mlp_2x10.n_iter_}")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(X["MW"], y, color="black", zorder=4, label="Actual Data")
    ax.plot(mw_smooth, lr.predict(mw_smooth), color="tab:red", linestyle="--", label="Linear Regression")
    ax.plot(mw_smooth, mlp_2x10.predict(mw_smooth), color="tab:blue", linewidth=2, label="Neural Network (10, 10)")
    ax.set_xlabel("Molecular Weight (MW)")
    ax.set_ylabel("Boiling Point (°C)")
    ax.set_title("Step 5: Linear Regression vs. Neural Network")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "step5_combined_comparison.png", dpi=200)
    plt.show()
    plt.close(fig)

    relu_inputs = np.maximum(0, X["MW"].values)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(X["MW"], relu_inputs, marker="o", color="tab:orange", label="ReLU(MW)")
    ax.set_xlabel("Input Molecular Weight (MW)")
    ax.set_ylabel("ReLU Output")
    ax.set_title("Step 5: ReLU Activation Applied to Input MW")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "step5_relu_input_plot.png", dpi=200)
    plt.show()
    plt.close(fig)

    # Step 6: Interactive custom architecture loop
    counter = 1
    while True:
        run_custom = input("\nBuild a custom neural network architecture? (y/n): ").strip().lower()
        if run_custom == "n":
            break
        if run_custom != "y":
            print("Enter 'y' or 'n'.")
            continue

        try:
            num_layers = int(input("How many hidden layers (1-4)? ").strip())
            if not 1 <= num_layers <= 4:
                raise ValueError
            neurons_per_layer = []
            for layer_num in range(1, num_layers + 1):
                n_neurons = int(input(f"Neurons in layer {layer_num} (1-10)? ").strip())
                if not 1 <= n_neurons <= 10:
                    raise ValueError
                neurons_per_layer.append(n_neurons)
        except ValueError:
            print("Please enter 1-4 layers and 1-10 neurons per layer.")
            continue

        arch = tuple(neurons_per_layer)
        custom_model = build_mlp(arch).fit(X, y)
        custom_metrics = compute_metrics(y, custom_model.predict(X))
        print(f"Architecture {arch} -> MAE: {custom_metrics['MAE']:.4f}, MSE: {custom_metrics['MSE']:.4f}, R2: {custom_metrics['R2']:.4f}, Epochs: {custom_model.n_iter_}")

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.scatter(X["MW"], y, color="black", zorder=4, label="Actual Data")
        ax.plot(mw_smooth, mlp_2x10.predict(mw_smooth), color="tab:blue", linestyle="--", label="Baseline MLP (10, 10)")
        ax.plot(mw_smooth, custom_model.predict(mw_smooth), color="tab:green", linewidth=2, label=f"Custom MLP {arch}")
        ax.set_xlabel("Molecular Weight (MW)")
        ax.set_ylabel("Boiling Point (°C)")
        ax.set_title(f"Step 6: Comparison with Baseline (10, 10) vs. {arch}")
        ax.legend()
        ax.grid(alpha=0.25)
        fig.tight_layout()
        save_name = f"step6_comparison_{'_'.join(map(str, arch))}_{counter}.png"
        fig.savefig(OUTPUT_DIR / save_name, dpi=200)
        plt.show()
        plt.close(fig)
        counter += 1


if __name__ == "__main__":
    main()