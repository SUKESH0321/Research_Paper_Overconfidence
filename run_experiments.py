"""
run_experiments.py - Master Orchestrator

Runs the complete pipeline:
1. Generate synthetic dataset
2. Train the plant disease classifier
3. Baseline (uncalibrated) evaluation
4. Learn temperature scaling on validation set
5. Temperature-scaled evaluation
6. MC Dropout evaluation
7. Create noisy test data → re-evaluate all methods
8. Generate comparison tables and figures
9. Save all outputs to outputs/

Usage:
    python run_experiments.py
"""

import os
import sys
import time
import numpy as np
import torch

# Project modules
import config
from dataset import generate_dataset, set_seed
from train import train_model, load_trained_model
from evaluate import evaluate_model, evaluate_with_temperature, print_evaluation_summary
from calibration import (compute_ece, compute_brier_score, plot_reliability_diagram,
                         plot_comparative_reliability, TemperatureScaler)
from mc_dropout import mc_dropout_inference
from noise import create_noisy_loader
from utils import (plot_training_history, create_comparison_table,
                   plot_comparison_bar_chart, plot_uncertainty_histogram,
                   plot_example_predictions, plot_confidence_distribution)


def run_evaluation_suite(model, loader, temperature, method_prefix, condition,
                          results_store, bin_data_store):
    """
    Run all three evaluation methods (Baseline, Temp Scaling, MC Dropout) on a loader.

    Args:
        model: trained model
        loader: DataLoader (clean or noisy)
        temperature: learned temperature value
        method_prefix: label prefix for this condition
        condition: "Clean" or "Noisy"
        results_store: dict to populate with results
        bin_data_store: dict to populate with bin data for reliability diagrams
    """
    # --- Baseline ---
    print(f"\n{'-'*60}")
    print(f"  BASELINE ({condition} Data)")
    print(f"{'-'*60}")
    baseline_results = evaluate_model(model, loader)
    ece_baseline, bin_data_baseline = compute_ece(
        baseline_results["confidences"], baseline_results["correctness"])
    brier_baseline = compute_brier_score(
        baseline_results["all_probs"], baseline_results["true_labels"])

    baseline_results["ece"] = ece_baseline
    baseline_results["brier"] = brier_baseline
    print_evaluation_summary(baseline_results, f"Baseline ({condition})")
    print(f"  ECE:    {ece_baseline:.4f}")
    print(f"  Brier:  {brier_baseline:.4f}")

    results_store[condition]["Baseline"] = baseline_results
    bin_data_store[condition]["Baseline"] = bin_data_baseline

    # --- Temperature Scaling ---
    print(f"\n{'-'*60}")
    print(f"  TEMPERATURE SCALING ({condition} Data)")
    print(f"{'-'*60}")
    temp_results = evaluate_with_temperature(model, loader, temperature)
    ece_temp, bin_data_temp = compute_ece(
        temp_results["confidences"], temp_results["correctness"])
    brier_temp = compute_brier_score(
        temp_results["all_probs"], temp_results["true_labels"])

    temp_results["ece"] = ece_temp
    temp_results["brier"] = brier_temp
    print_evaluation_summary(temp_results, f"Temp Scaling ({condition})")
    print(f"  ECE:    {ece_temp:.4f}")
    print(f"  Brier:  {brier_temp:.4f}")

    results_store[condition]["Temp Scaling"] = temp_results
    bin_data_store[condition]["Temp Scaling"] = bin_data_temp

    # --- MC Dropout ---
    print(f"\n{'-'*60}")
    print(f"  MC DROPOUT ({condition} Data)")
    print(f"{'-'*60}")
    mc_results = mc_dropout_inference(model, loader)
    ece_mc, bin_data_mc = compute_ece(
        mc_results["confidences"], mc_results["correctness"])
    brier_mc = compute_brier_score(
        mc_results["all_probs"], mc_results["true_labels"])

    mc_results["ece"] = ece_mc
    mc_results["brier"] = brier_mc
    print(f"  ECE:    {ece_mc:.4f}")
    print(f"  Brier:  {brier_mc:.4f}")

    results_store[condition]["MC Dropout"] = mc_results
    bin_data_store[condition]["MC Dropout"] = bin_data_mc


def main():
    """Main experiment pipeline."""
    total_start = time.time()
    set_seed()

    print("+" + "=" * 58 + "+")
    print("|  PLANT DISEASE OVERCONFIDENCE ANALYSIS                   |")
    print("|  Comparing: Baseline vs Temp Scaling vs MC Dropout       |")
    print("+" + "=" * 58 + "+")
    print(f"\n  Device: {config.DEVICE}")
    print(f"  Classes: {config.CLASS_NAMES}")
    print(f"  Images per class: {config.IMAGES_PER_CLASS}")

    # =========================================================================
    # STEP 1: Generate Synthetic Dataset
    # =========================================================================
    print("\n" + "=" * 60)
    print("STEP 1: GENERATING DATASET")
    print("=" * 60)
    train_loader, val_loader, test_loader, test_dataset = generate_dataset()

    # =========================================================================
    # STEP 2: Train Model
    # =========================================================================
    print("\n" + "=" * 60)
    print("STEP 2: TRAINING MODEL")
    print("=" * 60)

    if os.path.exists(config.MODEL_SAVE_PATH):
        print("  Found existing model checkpoint. Loading...")
        model = load_trained_model()
        history = None
    else:
        model, history = train_model(train_loader, val_loader)

    # Plot training history
    if history:
        plot_training_history(
            history,
            save_path=os.path.join(config.FIGURES_DIR, "training_history.png")
        )

    # =========================================================================
    # STEP 3: Learn Temperature on Validation Set
    # =========================================================================
    print("\n" + "=" * 60)
    print("STEP 3: LEARNING TEMPERATURE")
    print("=" * 60)

    temp_scaler = TemperatureScaler()
    optimal_temp = temp_scaler.fit(model, val_loader)
    print(f"\n  [OK] Optimal Temperature: {optimal_temp:.4f}")

    # =========================================================================
    # STEP 4: Evaluate on CLEAN Test Data (all 3 methods)
    # =========================================================================
    print("\n" + "=" * 60)
    print("STEP 4: EVALUATION ON CLEAN TEST DATA")
    print("=" * 60)

    results_store = {"Clean": {}, "Noisy": {}}
    bin_data_store = {"Clean": {}, "Noisy": {}}

    run_evaluation_suite(model, test_loader, optimal_temp, "", "Clean",
                          results_store, bin_data_store)

    # =========================================================================
    # STEP 5: Create Noisy Test Data & Evaluate (all 3 methods)
    # =========================================================================
    print("\n" + "=" * 60)
    print("STEP 5: EVALUATION ON NOISY TEST DATA")
    print("=" * 60)

    noisy_loader = create_noisy_loader(test_loader, noise_type="all")
    run_evaluation_suite(model, noisy_loader, optimal_temp, "", "Noisy",
                          results_store, bin_data_store)

    # =========================================================================
    # STEP 6: Generate All Outputs
    # =========================================================================
    print("\n" + "=" * 60)
    print("STEP 6: GENERATING OUTPUTS")
    print("=" * 60)

    # --- 6a. Comparison Table ---
    print("\n  [Table] Method Comparison:")
    create_comparison_table(
        results_store,
        save_path=os.path.join(config.TABLES_DIR, "comparison_table.txt")
    )

    # --- 6b. Reliability Diagrams (Clean Data) ---
    print("\n  [Figure] Reliability Diagrams (Clean)...")
    clean_bin_data = [bin_data_store["Clean"][m] for m in ["Baseline", "Temp Scaling", "MC Dropout"]]
    clean_ece = [results_store["Clean"][m]["ece"] for m in ["Baseline", "Temp Scaling", "MC Dropout"]]
    plot_comparative_reliability(
        clean_bin_data, clean_ece,
        ["Baseline", "Temp Scaling", "MC Dropout"],
        save_path=os.path.join(config.FIGURES_DIR, "reliability_clean.png"),
        suptitle="Reliability Diagrams - Clean Data"
    )

    # --- 6c. Reliability Diagrams (Noisy Data) ---
    print("  [Figure] Reliability Diagrams (Noisy)...")
    noisy_bin_data = [bin_data_store["Noisy"][m] for m in ["Baseline", "Temp Scaling", "MC Dropout"]]
    noisy_ece = [results_store["Noisy"][m]["ece"] for m in ["Baseline", "Temp Scaling", "MC Dropout"]]
    plot_comparative_reliability(
        noisy_bin_data, noisy_ece,
        ["Baseline", "Temp Scaling", "MC Dropout"],
        save_path=os.path.join(config.FIGURES_DIR, "reliability_noisy.png"),
        suptitle="Reliability Diagrams - Noisy Data"
    )

    # --- 6d. Individual Reliability Diagrams ---
    for condition in ["Clean", "Noisy"]:
        for method in ["Baseline", "Temp Scaling", "MC Dropout"]:
            method_clean = method.lower().replace(" ", "_")
            cond_clean = condition.lower()
            plot_reliability_diagram(
                bin_data_store[condition][method],
                title=f"{method} - {condition} Data",
                save_path=os.path.join(config.FIGURES_DIR,
                                       f"reliability_{method_clean}_{cond_clean}.png"),
                ece_value=results_store[condition][method]["ece"]
            )

    # --- 6e. Bar Charts ---
    print("  [Figure] Comparison Bar Charts...")
    for metric in ["accuracy", "ece", "avg_confidence"]:
        plot_comparison_bar_chart(
            results_store, metric=metric,
            save_path=os.path.join(config.FIGURES_DIR, f"comparison_{metric}.png")
        )

    # --- 6f. Uncertainty Histograms (MC Dropout) ---
    print("  [Figure] MC Dropout Uncertainty...")
    for condition in ["Clean", "Noisy"]:
        mc_res = results_store[condition]["MC Dropout"]
        cond_clean = condition.lower()
        plot_uncertainty_histogram(
            mc_res["uncertainties"], mc_res["correctness"],
            save_path=os.path.join(config.FIGURES_DIR, f"uncertainty_{cond_clean}.png")
        )

    # --- 6g. Confidence Distributions ---
    print("  [Figure] Confidence Distributions...")
    for condition in ["Clean", "Noisy"]:
        cond_clean = condition.lower()
        cond_results = {m: results_store[condition][m]
                        for m in ["Baseline", "Temp Scaling", "MC Dropout"]}
        plot_confidence_distribution(
            cond_results,
            save_path=os.path.join(config.FIGURES_DIR, f"confidence_dist_{cond_clean}.png")
        )

    # --- 6h. Example Predictions ---
    print("  [Figure] Example Predictions...")
    # Use baseline clean results and raw PIL images from test_dataset
    baseline_clean = results_store["Clean"]["Baseline"]
    sample_imgs = [test_dataset.images[i] for i in range(min(8, len(test_dataset)))]
    plot_example_predictions(
        sample_imgs,
        baseline_clean["true_labels"][:8],
        baseline_clean["predictions"][:8],
        baseline_clean["confidences"][:8],
        save_path=os.path.join(config.FIGURES_DIR, "example_predictions.png")
    )

    # MC Dropout examples with uncertainty
    mc_clean = results_store["Clean"]["MC Dropout"]
    plot_example_predictions(
        sample_imgs,
        mc_clean["true_labels"][:8],
        mc_clean["predictions"][:8],
        mc_clean["confidences"][:8],
        uncertainties=mc_clean["uncertainties"][:8],
        save_path=os.path.join(config.FIGURES_DIR, "example_predictions_mc.png")
    )

    # =========================================================================
    # FINAL SUMMARY
    # =========================================================================
    elapsed = time.time() - total_start

    print("\n" + "+" + "=" * 58 + "+")
    print("|  EXPERIMENT COMPLETE                                     |")
    print("+" + "=" * 58 + "+")
    print(f"\n  Total time: {elapsed:.1f}s ({elapsed/60:.1f} min)")
    print(f"\n  Outputs saved to: {config.OUTPUT_DIR}")
    print(f"    Figures: {config.FIGURES_DIR}")
    print(f"    Tables:  {config.TABLES_DIR}")

    print("\n  Key Findings:")
    print(f"    {'Method':<20} {'Clean ECE':>12} {'Noisy ECE':>12}")
    print(f"    {'-'*44}")
    for method in ["Baseline", "Temp Scaling", "MC Dropout"]:
        clean_ece_val = results_store["Clean"][method]["ece"]
        noisy_ece_val = results_store["Noisy"][method]["ece"]
        print(f"    {method:<20} {clean_ece_val:>12.4f} {noisy_ece_val:>12.4f}")

    print("\n  Done!")


if __name__ == "__main__":
    main()
