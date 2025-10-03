import numpy as np
import json

# ==============================================================================
# NED_PSEUDOCODE.PY - Conceptual Pipeline of Neuro-Ensemble Distillation
#
# This script illustrates the logical flow of the NED framework as described
# in Section 3 of the paper. Functions are placeholders for actual CL1 SDK
# implementation.
#
# ADAPTATION: Integration of MEA Configuration (Input/Output Groups)
# ==============================================================================

# Defines the path for the Policy IR (Intermediate Representation)
IR_PATH = "outputs/consensus_model.json"

# Constants for simulating the MEA topology (32 Neurons)
# These indices simulate the Input and Output electrode groups assigned by the
# CL1 platform.
INPUT_GROUP = list(range(0, 8))   # Neurons 0 to 7 are Input electrodes
OUTPUT_GROUP = list(range(24, 32)) # Neurons 24 to 31 are Output electrodes
NUM_NEURONS = 32


def stimulate(culture_id: str, task_stimulus: np.ndarray) -> bool:
    """
    Step 1: Stimulation of the biological substrate (Wetware).
    Executes stimulation only within the INPUT_GROUP.
    """
    print(f"[STEP 1] Stimulating culture {culture_id} via Input Group {INPUT_GROUP}...")
    # Placeholder: The task_stimulus would need to be mapped to the Input Group indices
    return True


def record_spikes(culture_id: str, duration_sec: int) -> np.ndarray:
    """
    Step 2: Recording the reaction (output) of the biological substrate.
    """
    print(f"[STEP 2] Recording spike trains from culture {culture_id} (Output Group {OUTPUT_GROUP})...")
    # Returns a simulated spike train array
    return np.random.rand(NUM_NEURONS, duration_sec * 1000)


def extract_policy_model(spike_data: np.ndarray) -> dict:
    """
    Step 3: System Identification / Policy Extraction.
    """
    print(f"[STEP 3] Extracting Policy (Weights/Delays) from I/O Data...")
    # Simulates the extraction of a 32x32 weight matrix
    weights = np.random.normal(0, 0.05, (NUM_NEURONS, NUM_NEURONS))
    delays = np.random.uniform(1, 5, (NUM_NEURONS, NUM_NEURONS))
    
    return {"weights": weights, "delays": delays}


def align_policies(policies: list) -> list:
    """
    Step 4a: Functional Alignment of Neuron Indices.
    Solves the neuron-matching problem across cultures.
    """
    print(f"[STEP 4a] Aligning {len(policies)} Policies (Neuron Matching)...")
    return policies


def distill_consensus(aligned_policies: list) -> dict:
    """
    Step 4b: Distillation and Ensemble Averaging.
    Calculates the Consensus Policy (mean of weights, median of delays).
    Calculates the NEDI (Neuro-Ensemble Distillation Index).
    """
    print(f"[STEP 4b] Calculating Consensus Policy and NEDI...")
    weights_stack = np.array([p["weights"] for p in aligned_policies])
    delays_stack = np.array([p["delays"] for p in aligned_policies])
    
    consensus_weights = np.mean(weights_stack, axis=0)
    consensus_delays = np.median(delays_stack, axis=0)
    
    # NEDI calculation (simulated)
    var_ensemble = np.var(weights_stack)
    var_consensus = np.var(consensus_weights)
    nedi = var_ensemble / var_consensus if var_consensus > 0 else np.inf
    
    return {
        "weights": consensus_weights,
        "delays": consensus_delays,
        "NEDI": nedi
    }


def replay_policy(consensus: dict, target_id: str):
    """
    Step 5: Replay of the Consensus Policy.
    """
    print(f"[STEP 5] Replaying Consensus Policy into Target Substrate/Hardware {target_id}...")
    return True


# ==============================================================================
# MAIN PIPELINE SIMULATION
# ==============================================================================
def run_ned_pipeline(ensemble_size=5):
    cultures = [f"Culture_{i+1}" for i in range(ensemble_size)]
    policies = []
    
    for culture_id in cultures:
        stimulate(culture_id, np.zeros((10, 10)))
        spike_data = record_spikes(culture_id, duration_sec=10)
        policy = extract_policy_model(spike_data)
        policies.append(policy)
        print("-" * 20)

    aligned = align_policies(policies)
    consensus = distill_consensus(aligned)

    # Saving the IR as JSON. Adding group metadata.
    consensus_ir = {
        "model_name": "ned_consensus_v1",
        "neurons": NUM_NEURONS,
        "parameters": {
            "weights": consensus["weights"].tolist(),
            "delays": consensus["delays"].tolist(),
        },
        "metadata": {
            "ensemble_size": ensemble_size, 
            "NEDI": consensus["NEDI"],
            # New, important metadata:
            "input_group_indices": INPUT_GROUP,
            "output_group_indices": OUTPUT_GROUP
        }
    }
    with open(IR_PATH, "w") as f:
        json.dump(consensus_ir, f, indent=2)
    
    print(f"\n[OUTPUT] Consensus Policy IR saved to {IR_PATH}")
    print(f"[NEDI] Achieved Variance Reduction (NEDI): {consensus['NEDI']:.3f}")
    
    replay_policy(consensus, "New_Culture_X_Silicon_Y")


if __name__ == "__main__":
    run_ned_pipeline(ensemble_size=5)
