# BB84 Quantum Key Distribution Protocol Simulation

**ELEC/PHYS 450/550 Quantum Computing, Spring 2026 Course Project**

A Qiskit simulation of the BB84 quantum key distribution protocol (Bennett & Brassard, 1984),
compared with the classical Diffie-Hellman key exchange. The point of the project is to show the
two things that make QKD different from classical key exchange: security that comes from physics
instead of a hardness assumption, and the ability to actually detect an eavesdropper.

## What the results show

| Result | Value | Theory |
|---|---|---|
| QBER, clean channel, no eavesdropper | 0.000 | 0.00 |
| QBER, intercept-resend eavesdropper | 0.278 | 0.25 |
| QBER, 3% depolarizing noise, no eavesdropper | 0.026 | about 0.02 |
| Chance of catching the eavesdropper (k samples) | follows 1 - (3/4)^k | 1 - (3/4)^k |
| Sifted-key length | about N/2 | N/2 |
| State tomography fidelity (clean) | 1.000 | 1.0 |
| State tomography fidelity (5% noise) | 0.92 to 1.00 | - |
| Diffie-Hellman brute-force attack scaling | O(2^n), doubling about every 1.02 bits | O(2^n) |

## Files

```
.
├── bb84_qkd_project.ipynb      # Main notebook: code plus explanations, already run
├── bb84_simulation.py          # Standalone script that reproduces every number and figure (~25 s)
├── BB84_QKD_Report.docx        # Report (Word)
├── BB84_QKD_Report.pdf         # Report (PDF)
├── results.json                # All numbers from the simulation
├── requirements.txt            # Pinned package versions
├── README.md                   # This file
└── figures/                    # All nine figures (PNG)
```

## Setup

Needs Python 3.10 or newer (I used 3.12). Make a fresh environment and install the requirements:

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Running it

Option A, the standalone script (fastest way to reproduce everything):

```bash
python3 bb84_simulation.py
```

This runs the whole thing in about 25 seconds, prints all the numbers, writes results.json, and
remakes every figure in figures/.

Option B, the notebook (best if you want to read the code with explanations):

```bash
jupyter notebook bb84_qkd_project.ipynb
```

The notebook is already run, so all the outputs and figures are there without re-running. To run it
again from scratch, use Kernel then Restart & Run All.

## A few notes on the design

- Why batch 8 rounds per circuit? One BB84 round only needs a single qubit, which is below the
  2 to 8 qubit range for the easy projects. So I put 8 rounds into one 8-qubit circuit. For
  N = 500 rounds that is 63 circuits. It also runs much faster because Aer only sets up once per batch.
- Eavesdropper model. The intercept-resend attack runs in two stages: Eve measures Alice's qubits
  in random bases, then re-prepares them and sends them to Bob. By the deferred measurement principle
  this is the same as a mid-circuit measurement, and it behaves better on the statevector backend.
- Tomography. The single-qubit density matrices come from the X, Y, Z expectation values (4000 shots
  each). Shot noise can make the matrix slightly invalid, so I project it back to a real density
  matrix before computing the fidelity.

## Reproducibility

Everything is seeded: NumPy, the random generator used for Diffie-Hellman, and the Aer measurement
sampler. Running the script or the notebook twice gives identical numbers.

## References

Main references (the full IEEE list is in the report):
1. C. H. Bennett and G. Brassard, "Quantum cryptography: Public key distribution and coin tossing," Proc. IEEE Int. Conf. Computers, Systems and Signal Processing, 1984.
2. P. W. Shor and J. Preskill, "Simple proof of security of the BB84 quantum key distribution protocol," Phys. Rev. Lett., vol. 85, no. 2, 2000.
3. W. Diffie and M. E. Hellman, "New directions in cryptography," IEEE Trans. Inf. Theory, vol. 22, no. 6, 1976.
4. M. A. Nielsen and I. L. Chuang, Quantum Computation and Quantum Information, Cambridge University Press, 2010.
