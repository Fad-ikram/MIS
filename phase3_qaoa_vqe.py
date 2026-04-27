import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy.optimize import minimize
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator

with open("medicinal_farm_dataset.json", "r") as f:
    data = json.load(f)

nodes = data["nodes"]
edges = data["edges"]
n     = data["dataset_info"]["num_plots"]
P     = data["dataset_info"]["penalty_P"]

Q = np.zeros((n, n))
for i in range(n):
    Q[i][i] = -1
for edge in edges:
    Q[edge["plot_i"]][edge["plot_j"]] = P

print("  Quantum Algorithms")
print(f"\n  Q matrix loaded successfully")
print(f"  Number of qubits : {n}")
print(f"  Edges            : {len(edges)}")
print(f"  Penalty P        : {P}")
print(f"\n  Known optimal solutions (from brute force):")
print(f"  -> 0101  Fennel + Thyme       energy = -2.0")
print(f"  -> 0110  Fennel + Peppermint  energy = -2.0")
print(f"  -> 1001  Wormwood + Thyme     energy = -2.0")

simulator = AerSimulator()

def compute_energy(bitstring, Q):
    x = np.array([int(b) for b in bitstring])
    return float(x @ Q @ x)

def run_circuit(circuit, shots=2048):
    qc = circuit.copy()
    qc.measure_all()
    job    = simulator.run(qc, shots=shots)
    counts = job.result().get_counts()
    return counts

def get_best(counts, Q):
    best_bs     = None
    best_energy = float('inf')
    for bitstring in counts:
        bs     = bitstring[::-1]
        energy = compute_energy(bs, Q)
        if energy < best_energy:
            best_energy = energy
            best_bs     = bs
    return best_bs, best_energy

def build_qaoa_circuit(gamma, beta, Q, n, edges):
    qc = QuantumCircuit(n)
    for i in range(n):
        qc.h(i)
    for i in range(n):
        qc.rz(2 * gamma * Q[i][i], i)
    for edge in edges:
        i = edge["plot_i"]
        j = edge["plot_j"]
        qc.cx(i, j)
        qc.rz(2 * gamma * Q[i][j], j)
        qc.cx(i, j)
    for i in range(n):
        qc.rx(2 * beta, i)
    return qc

def qaoa_objective(params, Q, n, edges, shots=1024):
    gamma, beta  = params
    qc           = build_qaoa_circuit(gamma, beta, Q, n, edges)
    counts       = run_circuit(qc, shots=shots)
    total_energy = 0
    total_shots  = sum(counts.values())
    for bitstring, count in counts.items():
        bs            = bitstring[::-1]
        energy        = compute_energy(bs, Q)
        total_energy += energy * count
    return total_energy / total_shots

print("QAOA")
print("\n  Building QAOA circuit (depth p=1)...")
print("  Running classical optimizer (COBYLA)...")

result_qaoa = minimize(
    qaoa_objective,
    [0.5, 0.5],
    args=(Q, n, edges),
    method='COBYLA',
    options={'maxiter': 100, 'rhobeg': 0.5}
)

optimal_gamma = result_qaoa.x[0]
optimal_beta  = result_qaoa.x[1]

print(f"  Optimization complete!")
print(f"  Optimal gamma   : {optimal_gamma:.4f} rad")
print(f"  Optimal beta    : {optimal_beta:.4f} rad")
print(f"  Iterations      : {result_qaoa.nfev}")
print(f"  Average energy  : {result_qaoa.fun:.4f}")

final_qaoa_circuit     = build_qaoa_circuit(optimal_gamma, optimal_beta, Q, n, edges)
qaoa_counts            = run_circuit(final_qaoa_circuit, shots=2048)
qaoa_best, qaoa_energy = get_best(qaoa_counts, Q)
qaoa_selected          = [nodes[i]["plant_name"] for i in range(n) if qaoa_best[i] == '1']

print(f"\n  QAOA RESULT")
print(f"  Best bitstring : {qaoa_best}")
print(f"  Selected plots : {', '.join(qaoa_selected)}")
print(f"  QUBO energy    : {qaoa_energy}")
print(f"  Valid solution : {'YES' if qaoa_energy == -2.0 else 'NO'}")

print(f"\n  Top 5 most sampled bitstrings:")
for bs, count in sorted(qaoa_counts.items(), key=lambda x: x[1], reverse=True)[:5]:
    fixed  = bs[::-1]
    energy = compute_energy(fixed, Q)
    plants = [nodes[i]["plant_name"] for i in range(n) if fixed[i] == '1']
    print(f"    {fixed}  count={count:4d}  energy={energy:5.1f}  -> {', '.join(plants) if plants else 'none'}")

def build_vqe_ansatz(params, n):
    qc = QuantumCircuit(n)
    for i in range(n):
        qc.ry(params[i], i)
    for i in range(n - 1):
        qc.cx(i, i + 1)
    for i in range(n):
        qc.ry(params[n + i], i)
    return qc

def vqe_objective(params, Q, n, shots=1024):
    qc           = build_vqe_ansatz(params, n)
    counts       = run_circuit(qc, shots=shots)
    total_energy = 0
    total_shots  = sum(counts.values())
    for bitstring, count in counts.items():
        bs            = bitstring[::-1]
        energy        = compute_energy(bs, Q)
        total_energy += energy * count
    return total_energy / total_shots

print(" VQE")
print(f"\n  Building VQE ansatz (hardware-efficient, 2 layers)...")
print(f"  Total parameters to optimize : {2 * n} angles")
print("  Running classical optimizer (COBYLA)...")

np.random.seed(42)
initial_vqe_params = np.random.uniform(0, 2 * np.pi, 2 * n)

result_vqe = minimize(
    vqe_objective,
    initial_vqe_params,
    args=(Q, n),
    method='COBYLA',
    options={'maxiter': 200, 'rhobeg': 0.5}
)

print(f"  Optimization complete!")
print(f"  Iterations      : {result_vqe.nfev}")
print(f"  Average energy  : {result_vqe.fun:.4f}")

final_vqe_circuit      = build_vqe_ansatz(result_vqe.x, n)
vqe_counts             = run_circuit(final_vqe_circuit, shots=2048)
vqe_best, vqe_energy   = get_best(vqe_counts, Q)
vqe_selected           = [nodes[i]["plant_name"] for i in range(n) if vqe_best[i] == '1']

print(f"\n  VQE RESULT")
print(f"  Best bitstring : {vqe_best}")
print(f"  Selected plots : {', '.join(vqe_selected)}")
print(f"  QUBO energy    : {vqe_energy}")
print(f"  Valid solution : {'YES' if vqe_energy == -2.0 else 'NO'}")

print(f"\n  Top 5 most sampled bitstrings:")
for bs, count in sorted(vqe_counts.items(), key=lambda x: x[1], reverse=True)[:5]:
    fixed  = bs[::-1]
    energy = compute_energy(fixed, Q)
    plants = [nodes[i]["plant_name"] for i in range(n) if fixed[i] == '1']
    print(f"    {fixed}  count={count:4d}  energy={energy:5.1f}  -> {', '.join(plants) if plants else 'none'}")

print("\n  COMPARATIVE ANALYSIS — QAOA vs VQE")
print(f"  Best bitstring     QAOA: {qaoa_best}       VQE: {vqe_best}")
print(f"  Best energy        QAOA: {qaoa_energy:.1f}         VQE: {vqe_energy:.1f}")
print(f"  Valid solution     QAOA: {'YES' if qaoa_energy == -2.0 else 'NO'}          VQE: {'YES' if vqe_energy == -2.0 else 'NO'}")
print(f"  Parameters         QAOA: 2 (gamma, beta)  VQE: {2*n} angles")
print(f"  Iterations         QAOA: {result_qaoa.nfev}            VQE: {result_vqe.nfev}")
print(f"  Circuit type       QAOA: Problem-specific VQE: Generic ansatz")
print(f"  Ansatz source      QAOA: From QUBO        VQE: Hardware-efficient")

if qaoa_energy <= vqe_energy:
    print("  QAOA found an equal or better solution.")
else:
    print("  VQE found an equal or better solution.")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("QAOA vs VQE — Medicinal Plant MIS Problem", fontsize=14, fontweight='bold')

qaoa_labels = [bs[::-1] for bs in qaoa_counts.keys()]
qaoa_values = list(qaoa_counts.values())
qaoa_colors = ['#2ecc71' if compute_energy(bs[::-1], Q) == -2.0
               else '#e74c3c' if compute_energy(bs[::-1], Q) > 0
               else '#f39c12' for bs in qaoa_counts.keys()]
top_qaoa = sorted(zip(qaoa_labels, qaoa_values, qaoa_colors), key=lambda x: -x[1])[:8]
axes[0].bar([x[0] for x in top_qaoa], [x[1] for x in top_qaoa],
            color=[x[2] for x in top_qaoa], edgecolor='black', linewidth=0.5)
axes[0].set_title(f"QAOA Results\nBest: {qaoa_best} -> {', '.join(qaoa_selected)} (energy={qaoa_energy})", fontsize=11)
axes[0].set_xlabel("Bitstring (x0 x1 x2 x3)")
axes[0].set_ylabel("Sample Count")
axes[0].tick_params(axis='x', rotation=45)

vqe_labels = [bs[::-1] for bs in vqe_counts.keys()]
vqe_values = list(vqe_counts.values())
vqe_colors = ['#2ecc71' if compute_energy(bs[::-1], Q) == -2.0
              else '#e74c3c' if compute_energy(bs[::-1], Q) > 0
              else '#f39c12' for bs in vqe_counts.keys()]
top_vqe = sorted(zip(vqe_labels, vqe_values, vqe_colors), key=lambda x: -x[1])[:8]
axes[1].bar([x[0] for x in top_vqe], [x[1] for x in top_vqe],
            color=[x[2] for x in top_vqe], edgecolor='black', linewidth=0.5)
axes[1].set_title(f"VQE Results\nBest: {vqe_best} -> {', '.join(vqe_selected)} (energy={vqe_energy})", fontsize=11)
axes[1].set_xlabel("Bitstring (x0 x1 x2 x3)")
axes[1].set_ylabel("Sample Count")
axes[1].tick_params(axis='x', rotation=45)

legend_elements = [
    Patch(facecolor='#2ecc71', label='Optimal (energy = -2.0)'),
    Patch(facecolor='#f39c12', label='Valid but suboptimal'),
    Patch(facecolor='#e74c3c', label='Invalid (conflict violated)')
]
fig.legend(handles=legend_elements, loc='lower center', ncol=3, fontsize=9)
plt.tight_layout(rect=[0, 0.08, 1, 1])
plt.savefig("qaoa_vs_vqe_results.png", dpi=150, bbox_inches='tight')

