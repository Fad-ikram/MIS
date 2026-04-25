"""
=============================================================
PHASE 3 — QAOA + VQE Implementation
Medicinal Plant Farm — Maximum Independent Set Problem
=============================================================
Plants  : Wormwood (x0), Fennel (x1), Peppermint (x2), Thyme (x3)
Edges   : E1(x0,x1), E2(x0,x2), E3(x2,x3)
Expected: One of 3 optimal bitstrings → 0101, 0110, 1001
          All have energy = -2.0
=============================================================
"""

import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import minimize

from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator

# ─────────────────────────────────────────────
# STEP 1 — Load dataset and rebuild Q matrix
# ─────────────────────────────────────────────
with open("medicinal_farm_dataset.json", "r") as f:
    data = json.load(f)

nodes  = data["nodes"]
edges  = data["edges"]
n      = data["dataset_info"]["num_plots"]   # 4 qubits
P      = data["dataset_info"]["penalty_P"]   # 3

# Rebuild Q matrix directly (no .npy file needed)
Q = np.zeros((n, n))
for i in range(n):
    Q[i][i] = -1
for edge in edges:
    Q[edge["plot_i"]][edge["plot_j"]] = P

print("  PHASE 3 — Quantum Algorithms")
print(f"\n  Q matrix loaded successfully")
print(f"  Number of qubits : {n}")
print(f"  Edges            : {len(edges)}")
print(f"  Penalty P        : {P}")
print(f"\n  Known optimal solutions (from brute force):")
print(f"  → 0101  Fennel + Thyme       energy = -2.0")
print(f"  → 0110  Fennel + Peppermint  energy = -2.0")
print(f"  → 1001  Wormwood + Thyme     energy = -2.0")

# ─────────────────────────────────────────────
# HELPER — Compute QUBO energy for a bitstring
# ─────────────────────────────────────────────
def compute_energy(bitstring, Q):
    """Compute E = x^T · Q · x for a given bitstring."""
    x = np.array([int(b) for b in bitstring])
    return float(x @ Q @ x)

# ─────────────────────────────────────────────
# HELPER — Sample circuit and get best result
# ─────────────────────────────────────────────
simulator = AerSimulator()

def sample_circuit(circuit, shots=1024):
    """Run circuit on simulator and return counts."""
    circuit.measure_all()
    job    = simulator.run(circuit, shots=shots)
    counts = job.result().get_counts()
    return counts

def best_bitstring(counts, Q):
    """Find the bitstring with lowest QUBO energy from measurement counts."""
    best_bs     = None
    best_energy = float('inf')
    for bitstring, count in counts.items():
        # Qiskit returns bitstrings in reverse order — fix it
        bs     = bitstring[::-1]
        energy = compute_energy(bs, Q)
        if energy < best_energy:
            best_energy = energy
            best_bs     = bs
    return best_bs, best_energy

# ─────────────────────────────────────────────
# ══════════════════════════════════════════════
#   PART A — QAOA
#   Quantum Approximate Optimization Algorithm
# ══════════════════════════════════════════════
# ─────────────────────────────────────────────
print("\n" + "=" * 55)
print("  PART A — QAOA")
print("=" * 55)

"""
HOW QAOA WORKS:
───────────────
QAOA uses two alternating layers:

1. COST layer (angle γ):
   Encodes your QUBO problem into the circuit.
   For each term in the Hamiltonian, applies a
   rotation gate that "feels" the energy landscape.

2. MIXER layer (angle β):
   Explores the solution space by rotating qubits.
   Allows the circuit to escape local minima.

These two layers alternate p times (circuit depth p).
A classical optimizer tunes γ and β to minimize energy.
We use p=1 for speed — enough for a 4-qubit problem.
"""

def build_qaoa_circuit(gamma, beta, Q, n, edges):
    """
    Build QAOA circuit with depth p=1.
    
    Step 1: Apply Hadamard to all qubits → equal superposition
            (every bitstring has equal probability at start)
    
    Step 2: Cost layer with angle gamma
            For diagonal terms → RZ rotation on each qubit
            For edge terms     → CNOT + RZ + CNOT (ZZ interaction)
    
    Step 3: Mixer layer with angle beta
            RX rotation on each qubit
            (allows transitions between states)
    """
    qc = QuantumCircuit(n)

    # ── Initial state: equal superposition ──
    for i in range(n):
        qc.h(i)

    # ── Cost layer (encodes the QUBO) ──
    # Diagonal terms: Q[i][i] · xi → RZ(2γ·Q[i][i]) on qubit i
    for i in range(n):
        qc.rz(2 * gamma * Q[i][i], i)

    # Off-diagonal terms: Q[i][j] · xi·xj → ZZ interaction
    # Implemented as: CNOT → RZ(2γ·Q[i][j]) → CNOT
    for edge in edges:
        i = edge["plot_i"]
        j = edge["plot_j"]
        qc.cx(i, j)
        qc.rz(2 * gamma * Q[i][j], j)
        qc.cx(i, j)

    # ── Mixer layer (explores solution space) ──
    for i in range(n):
        qc.rx(2 * beta, i)

    return qc

def qaoa_objective(params, Q, n, edges, shots=1024):
    """
    Objective function for classical optimizer.
    Runs the circuit and returns the average QUBO energy.
    The optimizer tries to minimize this value.
    """
    gamma, beta = params
    qc          = build_qaoa_circuit(gamma, beta, Q, n, edges)
    qc_copy     = qc.copy()
    qc_copy.measure_all()
    job         = simulator.run(qc_copy, shots=shots)
    counts      = job.result().get_counts()

    # Compute weighted average energy across all sampled bitstrings
    total_energy = 0
    total_shots  = sum(counts.values())
    for bitstring, count in counts.items():
        bs            = bitstring[::-1]   # fix Qiskit reverse order
        energy        = compute_energy(bs, Q)
        total_energy += energy * count

    return total_energy / total_shots

# ── Run QAOA optimization ──
print("\n  Building QAOA circuit (depth p=1)...")
print("  Running classical optimizer (COBYLA)...")
print("  This tunes γ (cost angle) and β (mixer angle)...\n")

# Initial parameters — start from reasonable guess
initial_params = [0.5, 0.5]
qaoa_energies  = []   # track convergence

def qaoa_callback(params):
    energy = qaoa_objective(params, Q, n, edges)
    qaoa_energies.append(energy)

result_qaoa = minimize(
    qaoa_objective,
    initial_params,
    args=(Q, n, edges),
    method='COBYLA',
    options={'maxiter': 100, 'rhobeg': 0.5}
)

optimal_gamma = result_qaoa.x[0]
optimal_beta  = result_qaoa.x[1]

print(f"  Optimization complete!")
print(f"  Optimal γ (cost angle)  : {optimal_gamma:.4f} rad")
print(f"  Optimal β (mixer angle) : {optimal_beta:.4f} rad")
print(f"  Optimizer iterations    : {result_qaoa.nfev}")
print(f"  Final average energy    : {result_qaoa.fun:.4f}")

# ── Sample final QAOA circuit with optimal parameters ──
final_qaoa_circuit = build_qaoa_circuit(optimal_gamma, optimal_beta, Q, n, edges)
qaoa_counts        = sample_circuit(final_qaoa_circuit, shots=2048)
qaoa_best, qaoa_energy = best_bitstring(qaoa_counts, Q)

# Map bitstring back to plant names
qaoa_selected = [nodes[i]["plant_name"] for i in range(n) if qaoa_best[i] == '1']

print(f"\n  ── QAOA RESULT ──")
print(f"  Best bitstring : {qaoa_best}")
print(f"  Selected plots : {', '.join(qaoa_selected)}")
print(f"  QUBO energy    : {qaoa_energy}")
print(f"  Valid solution : {'✓ YES' if qaoa_energy == -2.0 else '✗ NO'}")

# ── Print top 5 most measured bitstrings ──
print(f"\n  Top 5 most sampled bitstrings:")
sorted_counts = sorted(qaoa_counts.items(), key=lambda x: x[1], reverse=True)[:5]
for bs, count in sorted_counts:
    fixed_bs = bs[::-1]
    energy   = compute_energy(fixed_bs, Q)
    plants   = [nodes[i]["plant_name"] for i in range(n) if fixed_bs[i] == '1']
    print(f"    {fixed_bs}  count={count:4d}  energy={energy:5.1f}  → {', '.join(plants) if plants else 'none'}")

# ─────────────────────────────────────────────
# ══════════════════════════════════════════════
#   PART B — VQE
#   Variational Quantum Eigensolver
# ══════════════════════════════════════════════
# ─────────────────────────────────────────────
print("\n" + "=" * 55)
print("  PART B — VQE")
print("=" * 55)

"""
HOW VQE WORKS:
──────────────
VQE uses a general parameterized circuit called an ANSATZ.
Unlike QAOA, the ansatz has NO knowledge of the problem structure.
It is a general-purpose circuit that can represent many states.

Our ansatz (hardware-efficient):
  Layer 1: RY(θ) rotation on every qubit
           (rotates each qubit independently)
  Layer 2: CNOT entanglement between neighboring qubits
           (creates correlations between qubits)
  Layer 3: RY(θ) rotation on every qubit again
           (fine-tunes after entanglement)

Total parameters: 2 × n = 8 angles to optimize

The classical optimizer tunes all 8 angles to minimize
the expected QUBO energy — same goal as QAOA but with
a completely different circuit architecture.

KEY DIFFERENCE FROM QAOA:
  QAOA → circuit shape comes FROM the problem (cost + mixer)
  VQE  → circuit shape is generic, problem only in energy eval
"""

def build_vqe_ansatz(params, n):
    """
    Hardware-efficient ansatz:
    - Layer of RY rotations (parameterized)
    - Layer of CNOT gates (entanglement)  
    - Layer of RY rotations (parameterized)
    
    params: array of 2*n angles
    """
    qc = QuantumCircuit(n)

    # ── First RY layer ──
    for i in range(n):
        qc.ry(params[i], i)

    # ── Entanglement layer (linear chain of CNOTs) ──
    # Creates correlations between neighboring qubits
    for i in range(n - 1):
        qc.cx(i, i + 1)

    # ── Second RY layer ──
    for i in range(n):
        qc.ry(params[n + i], i)

    return qc

def vqe_objective(params, Q, n, shots=1024):
    """
    Objective function for VQE.
    Runs ansatz circuit and returns average QUBO energy.
    """
    qc      = build_vqe_ansatz(params, n)
    qc_copy = qc.copy()
    qc_copy.measure_all()
    job     = simulator.run(qc_copy, shots=shots)
    counts  = job.result().get_counts()

    total_energy = 0
    total_shots  = sum(counts.values())
    for bitstring, count in counts.items():
        bs            = bitstring[::-1]
        energy        = compute_energy(bs, Q)
        total_energy += energy * count

    return total_energy / total_shots

# ── Run VQE optimization ──
print("\n  Building VQE ansatz (hardware-efficient, 2 layers)...")
print(f"  Total parameters to optimize : {2 * n} angles")
print("  Running classical optimizer (COBYLA)...")
print("  This tunes all RY rotation angles...\n")

# Random initial parameters between 0 and 2π
np.random.seed(42)
initial_vqe_params = np.random.uniform(0, 2 * np.pi, 2 * n)
vqe_energies       = []

result_vqe = minimize(
    vqe_objective,
    initial_vqe_params,
    args=(Q, n),
    method='COBYLA',
    options={'maxiter': 200, 'rhobeg': 0.5}
)

print(f"  Optimization complete!")
print(f"  Optimizer iterations : {result_vqe.nfev}")
print(f"  Final average energy : {result_vqe.fun:.4f}")
print(f"  Optimal angles (θ)   : {[f'{a:.3f}' for a in result_vqe.x]}")

# ── Sample final VQE circuit with optimal parameters ──
final_vqe_circuit          = build_vqe_ansatz(result_vqe.x, n)
vqe_counts                 = sample_circuit(final_vqe_circuit, shots=2048)
vqe_best, vqe_energy       = best_bitstring(vqe_counts, Q)
vqe_selected               = [nodes[i]["plant_name"] for i in range(n) if vqe_best[i] == '1']

print(f"\n  ── VQE RESULT ──")
print(f"  Best bitstring : {vqe_best}")
print(f"  Selected plots : {', '.join(vqe_selected)}")
print(f"  QUBO energy    : {vqe_energy}")
print(f"  Valid solution : {'✓ YES' if vqe_energy == -2.0 else '✗ NO'}")

print(f"\n  Top 5 most sampled bitstrings:")
sorted_vqe = sorted(vqe_counts.items(), key=lambda x: x[1], reverse=True)[:5]
for bs, count in sorted_vqe:
    fixed_bs = bs[::-1]
    energy   = compute_energy(fixed_bs, Q)
    plants   = [nodes[i]["plant_name"] for i in range(n) if fixed_bs[i] == '1']
    print(f"    {fixed_bs}  count={count:4d}  energy={energy:5.1f}  → {', '.join(plants) if plants else 'none'}")

# ─────────────────────────────────────────────
# STEP — Comparative Analysis
# ─────────────────────────────────────────────
print("\n" + "=" * 55)
print("  COMPARATIVE ANALYSIS — QAOA vs VQE")
print("=" * 55)

print(f"""
  ┌─────────────────────┬──────────────┬──────────────┐
  │ Metric              │     QAOA     │     VQE      │
  ├─────────────────────┼──────────────┼──────────────┤
  │ Best bitstring      │   {qaoa_best}   │   {vqe_best}   │
  │ Best energy         │    {qaoa_energy:.1f}      │    {vqe_energy:.1f}      │
  │ Valid solution      │ {'✓ YES' if qaoa_energy==-2.0 else '✗ NO ':6s}       │ {'✓ YES' if vqe_energy==-2.0 else '✗ NO ':6s}       │
  │ Parameters          │  2 (γ, β)    │  {2*n} angles    │
  │ Iterations          │  {result_qaoa.nfev:<5d}        │  {result_vqe.nfev:<5d}        │
  │ Circuit type        │ Problem-spec │   Generic    │
  │ Ansatz source       │ From QUBO    │ Hardware-eff │
  └─────────────────────┴──────────────┴──────────────┘
""")

print("  KEY ARCHITECTURAL DIFFERENCE:")
print("  QAOA → Circuit is DESIGNED from your problem.")
print("         Cost layer directly encodes conflict edges.")
print("         Mixer layer is always the same (RX gates).")
print()
print("  VQE  → Circuit is GENERIC — knows nothing about")
print("         your problem. Problem only enters through")
print("         the energy evaluation, not the circuit shape.")
print()
print("  CONCLUSION:")
if qaoa_energy <= vqe_energy:
    print("  QAOA found an equal or better solution.")
    print("  This is expected — problem-specific circuits")
    print("  have an advantage on structured problems like MIS.")
else:
    print("  VQE found an equal or better solution.")
    print("  The generic ansatz was expressive enough")
    print("  to capture the MIS ground state.")

# ─────────────────────────────────────────────
# STEP — Save comparison chart
# ─────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("QAOA vs VQE — Medicinal Plant MIS Problem", fontsize=14, fontweight='bold')

# QAOA bar chart
qaoa_labels  = [bs[::-1] for bs in qaoa_counts.keys()]
qaoa_values  = list(qaoa_counts.values())
qaoa_colors  = ['#2ecc71' if compute_energy(bs[::-1], Q) == -2.0
                else '#e74c3c' if compute_energy(bs[::-1], Q) > 0
                else '#f39c12'
                for bs in qaoa_counts.keys()]

top_qaoa = sorted(zip(qaoa_labels, qaoa_values, qaoa_colors), key=lambda x: -x[1])[:8]
axes[0].bar([x[0] for x in top_qaoa], [x[1] for x in top_qaoa],
            color=[x[2] for x in top_qaoa], edgecolor='black', linewidth=0.5)
axes[0].set_title(f"QAOA Results\nBest: {qaoa_best} → {', '.join(qaoa_selected)} (energy={qaoa_energy})", fontsize=11)
axes[1].set_title(f"VQE Results\nBest: {vqe_best} → {', '.join(vqe_selected)} (energy={vqe_energy})", fontsize=11)
axes[0].set_xlabel("Bitstring (x0 x1 x2 x3)")
axes[0].set_ylabel("Sample Count")
axes[0].tick_params(axis='x', rotation=45)
axes[0].axhline(y=0, color='black', linewidth=0.5)

# VQE bar chart
vqe_labels  = [bs[::-1] for bs in vqe_counts.keys()]
vqe_values  = list(vqe_counts.values())
vqe_colors  = ['#2ecc71' if compute_energy(bs[::-1], Q) == -2.0
               else '#e74c3c' if compute_energy(bs[::-1], Q) > 0
               else '#f39c12'
               for bs in vqe_counts.keys()]

top_vqe = sorted(zip(vqe_labels, vqe_values, vqe_colors), key=lambda x: -x[1])[:8]
axes[1].bar([x[0] for x in top_vqe], [x[1] for x in top_vqe],
            color=[x[2] for x in top_vqe], edgecolor='black', linewidth=0.5)
axes[1].set_title(f"VQE Results\nBest: {vqe_best} (energy={vqe_energy})", fontsize=11)
axes[1].set_xlabel("Bitstring (x0 x1 x2 x3)")
axes[1].set_ylabel("Sample Count")
axes[1].tick_params(axis='x', rotation=45)

# Legend
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='#2ecc71', label='Optimal (energy = -2.0)'),
    Patch(facecolor='#f39c12', label='Valid but suboptimal'),
    Patch(facecolor='#e74c3c', label='Invalid (conflict violated)')
]
fig.legend(handles=legend_elements, loc='lower center', ncol=3, fontsize=9)
plt.tight_layout(rect=[0, 0.08, 1, 1])
plt.savefig("qaoa_vs_vqe_results.png", dpi=150, bbox_inches='tight')
print("\n  Chart saved → qaoa_vs_vqe_results.png")

print("\n" + "=" * 55)
print("  PHASE 3 COMPLETE")
print("  All phases done — ready for presentation!")
print("=" * 55)