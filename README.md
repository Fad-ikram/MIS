# 🌿 Medicinal Plant Farm — Quantum Optimization with QAOA & VQE

A quantum computing project developed for the **AiQC Q-Day MiniHackathon**, solving a real-world pharmaceutical crop planning problem using variational quantum algorithms.

---

## 🧪 Problem Statement

A pharmaceutical company grows medicinal herbs across isolated farm plots to extract active compounds. Certain plants are **allelopathic** or share **pest vectors** — planting them adjacent to each other contaminates the extract and fails pharmacopeial quality standards.

The goal is to find the **largest set of plots** where no two incompatible plants are neighbors, ensuring pharmaceutical purity across all harvested compounds.

This is modeled as a **Maximum Independent Set (MIS)** problem on a graph.

---

## 🌱 Dataset — 4 Medicinal Plants

| Plot | Plant | Active Compound | Pharmaceutical Use |
|------|-------|----------------|--------------------|
| P1 | Wormwood (*Artemisia absinthium*) | Artemisinin | Antimalarial (WHO Essential Medicine) |
| P2 | Fennel (*Foeniculum vulgare*) | Anethole | Antispasmodic, digestive aid |
| P3 | Peppermint (*Mentha piperita*) | Menthol | Analgesic, IBS treatment |
| P4 | Thyme (*Thymus vulgaris*) | Thymol | Antimicrobial, respiratory |

### Conflict Graph (Edges)

```
Fennel — Wormwood — Peppermint — Thyme
```

| Conflict | Plants | Reason |
|----------|--------|--------|
| E1 | Wormwood ↔ Fennel | Allelopathy — anethole suppresses artemisinin biosynthesis |
| E2 | Wormwood ↔ Peppermint | Shared aphid pest vector (*Aphis gossypii*) |
| E3 | Peppermint ↔ Thyme | Cross-aromatic contamination of monoterpene profiles |

---

## ⚛️ Quantum Approach

### Phase 1 — Dataset
Graph modeled as nodes (plots) and edges (incompatibilities), stored in JSON.

### Phase 2 — QUBO Formulation
The MIS problem is formulated as a **Quadratic Unconstrained Binary Optimization (QUBO)**:

$$E(x) = -\sum_i x_i + P \sum_{(i,j) \in \text{edges}} x_i x_j$$

Where `xᵢ ∈ {0,1}` represents whether plot i is selected, and `P = 3` is the penalty for constraint violations. This produces a 4×4 Q matrix fed into the quantum circuits.

### Phase 3 — Quantum Algorithms

**QAOA** (Quantum Approximate Optimization Algorithm)
- Problem-specific circuit with cost and mixer layers
- 2 parameters (γ, β) optimized with COBYLA
- Converged in 31 iterations

**VQE** (Variational Quantum Eigensolver)
- Hardware-efficient ansatz (RY + CNOT layers)
- 8 parameters optimized with COBYLA
- Converged in 79 iterations

Both algorithms were run on a **classical quantum simulator** (Qiskit Aer).

## 🔬 Quantum Circuits

### QAOA Circuit (1 Layer)
The QAOA circuit alternates between a cost layer (RZ gates encoding 
the QUBO) and a mixer layer (RX gates exploring the solution space).

![QAOA Circuit](images/qaoa_circuit.png)

**Reading the circuit left to right:**
- `H` gates → equal superposition (all solutions equally likely)
- `RZ(-2)` gates → diagonal terms of Q matrix (reward per plant)
- `ZZ(6)` connections → conflict edges penalty (P=3, so 2×3=6)
- `RX(2)` gates → mixer layer (explores solution space)

### Decomposed View (Basic Quantum Gates)
The same circuit broken down into primitive gates as executed 
on real quantum hardware.

![QAOA Circuit Decomposed](images/qaoa_circuit_decomposed.png)

**Gate legend:**
- `U(π/2, 0, π)` → equivalent to Hadamard gate
- `P(-2)` → phase gate encoding the reward term
- `CNOT + RZ(6) + CNOT` → implementation of the ZZ interaction
- `R(2,0)` → final mixer rotation

### Results
![QAOA vs VQE Results](images/qaoa_vs_vqe_results.png)

---

## 📊 Results

| Metric | QAOA | VQE |
|--------|------|-----|
| Best bitstring | `0101` | `0101` |
| Selected plants | Fennel + Thyme | Fennel + Thyme |
| QUBO energy | -2.0 ✓ | -2.0 ✓ |
| Parameters | 2 | 8 |
| Iterations | 31 | 79 |

Both algorithms successfully found the optimal MIS solution with energy `-2.0`. QAOA was more efficient due to its problem-specific circuit architecture.

All 3 optimal solutions (`0101`, `0110`, `1001`) were verified by brute force across all 2⁴ = 16 bitstrings.

---

## 🛠️ Tech Stack

- **Python 3**
- **Qiskit** — quantum circuit construction
- **Qiskit Aer** — classical quantum simulator
- **NumPy** — Q matrix construction
- **SciPy** — COBYLA classical optimizer
- **Matplotlib** — results visualization

---


## ▶️ How to Run

```bash
pip install qiskit qiskit-aer scipy numpy matplotlib
python phase2_qubo.py
python phase3_qaoa_vqe.py
```

