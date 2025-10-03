import numpy as np
import matplotlib.pyplot as plt
import os
from simulation_basic import LIFCulture, ensemble_average, run_simulation

# ==============================================================================
# HEATMAPS.PY - Generates the heatmaps for visualizing variance reduction
#
# Runs as a standalone script to graphically display the simulation and
# consensus results.
# ==============================================================================

OUTPUTS_DIR = "outputs"
os.makedirs(OUTPUTS_DIR, exist_ok=True)
HEATMAP_PATH = os.path.join(OUTPUTS_DIR, "heatmaps.png")


def plot_heatmaps(cultures: list, consensus_weights: np.ndarray, out_path: str):
    """
    Generates a series of heatmaps: individual cultures vs. consensus.
    Visualizes the smoothing of noise through ensemble averaging.
    """
    num_cultures = len(cultures)
    
    # Create the figure: N cultures + 1 consensus
    fig, axes = plt.subplots(1, num_cultures + 1, figsize=(3 * (num_cultures + 1), 4))
    
    # Ensure a common color scale (important for comparison)
    all_weights = np.array([c.weights for c in cultures] + [consensus_weights])
    vmin = np.min(all_weights)
    vmax = np.max(all_weights)
    
    # 1. Heatmaps of individual Bio Cultures
    for i, c in enumerate(cultures):
        im = axes[i].imshow(c.weights, cmap="seismic", aspect="auto", vmin=vmin, vmax=vmax)
        axes[i].set_title(f"Bio Model {i+1} (Noisy)")
        axes[i].set_xticks([])
        axes[i].set_yticks([])
    
    # 2. Heatmap of the Consensus Policy
    im = axes[-1].imshow(consensus_weights, cmap="seismic", aspect="auto", vmin=vmin, vmax=vmax)
    axes[-1].set_title("NED Consensus (Robust)")
    axes[-1].set_xticks([])
    axes[-1].set_yticks([])
    
    # Color bar for the entire figure
    cbar_ax = fig.add_axes([0.92, 0.15, 0.01, 0.7]) # [left, bottom, width, height]
    fig.colorbar(im, cax=cbar_ax, label="Synaptic Weight Strength")

    fig.suptitle("Policy Smoothing through Neuro-Ensemble Distillation (NED)", fontsize=14)
    plt.tight_layout(rect=[0, 0, 0.9, 1]) # Make space for the color bar
    
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"\n[PLOT] Heatmaps saved to {out_path}")


if __name__ == "__main__":
    # Run the simulation to generate the data
    cultures, consensus_weights, nedi = run_simulation(ensemble_size=4, num_neurons=32)
    
    # Plot the results
    plot_heatmaps(cultures, consensus_weights, HEATMAP_PATH)
