import numpy as np
import json
import os

# ==============================================================================
# SIMULATION_BASIC.PY - Core Logic of the NED Simulation
#
# Simulates the training of LIF cultures, ensemble averaging, and the export
# of the Consensus Policy IR (Intermediate Representation).
# ==============================================================================

# Output path for the Consensus Policy IR
IR_PATH = "outputs/consensus_model.json"
OUTPUTS_DIR = "outputs"
os.makedirs(OUTPUTS_DIR, exist_ok=True)


class LIFCulture:
    """
    Simulated neuronal culture based on a simplified LIF Policy model.
    """
    def __init__(self, num_neurons=32, noise_scale=0.05, drift_scale=0.01, seed=None):
        self.num_neurons = num_neurons
        self.noise_scale = noise_scale
        self.drift_scale = drift_scale
        if seed is not None:
            np.random.seed(seed)
            
        # Initialization: Weights and Delays (Policy Parameters)
        self.weights = np.random.normal(0, 0.1, (num_neurons, num_neurons))
        self.delays = np.random.uniform(1, 5, (num_neurons, num_neurons))

    def train(self, epochs=50):
        """
        Simulates the training process including biological instability.
        Weights randomly drift to simulate non-reproducibility.
        """
        for _ in range(epochs):
            # Simulation of synaptic drift (systematic error)
            drift = self.drift_scale * np.random.randn(*self.weights.shape)
            # Simulation of biological noise (unsystematic error)
            noise = self.noise_scale * np.random.randn(*self.weights.shape)
            
            self.weights += drift + noise
        
        # Normalization of weights
        self.weights = np.clip(self.weights, -1.0, 1.0)
        return self.weights, self.delays


def ensemble_average(cultures: list, noise_reduction_factor=1.0):
    """
    Step 4: Ensemble Averaging and Policy Distillation.
    Averages the weight matrices and delays.
    """
    weights_stack = np.array([c.weights for c in cultures])
    delays_stack = np.array([c.delays for c in cultures])
    
    # Consensus Calculation: Mean for Weights (Synaptic Strengths)
    avg_weights = np.mean(weights_stack, axis=0)
    # Consensus Calculation: Median for Delays (robust against outliers)
    avg_delays = np.median(delays_stack, axis=0)
    
    return avg_weights, avg_delays


def calculate_nedi(cultures: list, consensus_weights: np.ndarray) -> float:
    """
    Calculation of the Neuro-Ensemble Distillation Index (NEDI).
    NEDI = Var(Ensemble) / Var(Consensus)
    A value > 1.0 indicates successful variance reduction.
    """
    weights_stack = np.array([c.weights for c in cultures])
    
    # 1. Variance of individual cultures (Ensemble scatter)
    var_ensemble = np.var(weights_stack)
    
    # 2. Variance of the averaged policy
    var_consensus = np.var(consensus_weights)
    
    nedi = var_ensemble / var_consensus if var_consensus > 1e-9 else np.inf
    return nedi


def run_simulation(ensemble_size=5, num_neurons=32):
    """
    Runs the complete NED simulation and saves the IR.
    """
    print(f"--- Starting NED Simulation (Ensemble Size: {ensemble_size}) ---")
    
    # 1. Ensemble Parallelization and Training
    cultures = [LIFCulture(num_neurons=num_neurons, seed=i) for i in range(ensemble_size)]
    for i, c in enumerate(cultures):
        print(f"Training Culture {i+1}...")
        c.train(epochs=50)

    # 2. Ensemble Averaging
    consensus_weights, consensus_delays = ensemble_average(cultures)
    
    # 3. NEDI Calculation
    nedi = calculate_nedi(cultures, consensus_weights)
    print(f"\n[Result] NEDI (Variance Reduction): {nedi:.3f}")

    # 4. Saving the Consensus Policy IR (JSON Specification)
    model = {
        "model_name": "simulated_consensus_v1",
        "neurons": num_neurons,
        "parameters": {
            # Important: NumPy arrays must be converted to native lists
            "weights": consensus_weights.tolist(),
            "delays": consensus_delays.tolist(),
        },
        "metadata": {
            "ensemble_size": ensemble_size,
            "NEDI": nedi,
            "simulated_model": "LIF-based"
        }
    }
    with open(IR_PATH, "w") as f:
        json.dump(model, f, indent=2)
    
    print(f"--- Export complete. IR saved to {IR_PATH} ---")
    return cultures, consensus_weights, nedi


if __name__ == "__main__":
    run_simulation()
