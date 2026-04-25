import json
import numpy as np

#Load the dataset
with open("medicinal_farm_dataset.json", "r") as f:
    data = json.load(f)

nodes         = data["nodes"]
edges         = data["edges"]
adj_matrix    = np.array(data["adjacency_matrix"]["matrix"])
n             = data["dataset_info"]["num_plots"]
P             = data["dataset_info"]["penalty_P"]

print("QUBO Matrix Construction")
print(f"\n  Number of plots (qubits) : {n}")
print(f"  Number of conflict edges : {len(edges)}")
print(f"  Penalty value P          : {P}")
print(f"  Why P={P}? Because P must be > 2")
print(f"  (reward per plant = 1, penalty must overpower it)\n")

# STEP 2 — Initialize the Q matrix
Q = np.zeros((n, n))

print("  Q matrix after initialization (all zeros):")
print(Q)
print()

# Fill diagonal entries (rewards)

for i in range(n):
    Q[i][i] = -1

print("  Q matrix after filling diagonal (reward = -1):")
print(Q)
print()
print("  Diagonal entries:")
for node in nodes:
    i = node["plot_id"]
    print(f"    Q[{i}][{i}] = -1   ← reward for selecting {node['plant_name']}")
print()

print("  Filling off-diagonal penalty entries from edges...")
print()

for edge in edges:
    i = edge["plot_i"]
    j = edge["plot_j"]
    Q[i][j] = P
    print(f"    {edge['edge_id']}: {edge['plant_i']} ↔ {edge['plant_j']}")
    print(f"         Q[{i}][{j}] = +{P}  (penalty if both selected)")
    print(f"         Reason: {edge['conflict_type']}")
    print()

# Final Q matrix
print("  FINAL Q MATRIX")
print()
print("        x0    x1    x2    x3")
labels = ["x0", "x1", "x2", "x3"]
for i in range(n):
    row_str = f"  {labels[i]}  ["
    for j in range(n):
        row_str += f"  {int(Q[i][j]):2d}  "
    row_str += "]"
    print(row_str)
print()


print("  BRUTE FORCE VERIFICATION 16bitStrings")
print()
print(f"  {'Bitstring':<12} {'Plants Selected':<35} {'Energy':>8}  {'Valid?'}")
print(f"  {'-'*9:<12} {'-'*33:<35} {'-'*6:>8}  {'-'*6}")

results = []

for decimal in range(2**n):
    # Convert decimal to bitstring of length n
    bitstring = format(decimal, f'0{n}b')
    x = np.array([int(b) for b in bitstring])

    # Compute QUBO energy: E = x^T · Q · x
    energy = x @ Q @ x

    # Find which plants are selected
    selected = [nodes[i]["plant_name"] for i in range(n) if x[i] == 1]
    selected_str = ", ".join(selected) if selected else "none"

    # no two conflicting plants both selected
    valid = True
    for edge in edges:
        if x[edge["plot_i"]] == 1 and x[edge["plot_j"]] == 1:
            valid = False
            break

    valid_str = "✓" if valid else "✗ conflict"
    results.append((bitstring, selected_str, energy, valid))
    print(f"  {bitstring:<12} {selected_str:<35} {energy:>8.1f}  {valid_str}")

print()

# Find optimal solutions
min_energy = min(r[2] for r in results if r[3])  # lowest energy among valid
optimal    = [r for r in results if r[3] and r[2] == min_energy]

print("  OPTIMAL SOLUTIONS =lowest energy")
print()
for r in optimal:
    print(f"  Bitstring : {r[0]}")
    print(f"  Selected  : {r[1]}")
    print(f"  Energy    : {r[2]}")
    print()

print(f"  Maximum Independent Set size : {max(r[0].count('1') for r in optimal)}")
print(f"  Number of optimal solutions  : {len(optimal)}")
print()
print("    These are the bitstrings your QAOA and VQE")
print("    circuits should return in Phase 3.")

# Export Q matrix for Phase 3
np.save("Q_matrix.npy", Q)
print("  Q matrix saved to Q_matrix.npy")
print("  (QAOA + VQE) will load this directly.")
