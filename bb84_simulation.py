"""
BB84 Quantum Key Distribution Protocol Simulation - Optimized
ELEC/PHYS 450/550 Quantum Computing - Spring 2026 Project
"""
import os, time, json, random
from math import sqrt, log
import numpy as np
import matplotlib.pyplot as plt
from qiskit import QuantumCircuit, ClassicalRegister
from qiskit.quantum_info import DensityMatrix, state_fidelity, Statevector
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error

# Fixed seeds everywhere so the whole project is reproducible run-to-run.
np.random.seed(42)
rng_dh = random.Random(2026)   # seeded RNG for the Diffie-Hellman demo/scaling
AER_SEED = 1234                # base seed for the Aer measurement sampler

FIG_DIR = "figures"
os.makedirs(FIG_DIR, exist_ok=True)

C_CLASSICAL = "#D55E00"
C_QUANTUM   = "#0072B2"
C_EVE       = "#CC79A7"
C_NOISE     = "#009E73"

plt.rcParams.update({
    "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
    "legend.fontsize": 10, "figure.dpi": 110, "savefig.dpi": 160,
    "savefig.bbox": "tight",
})

results = {}
QUBITS_PER_BATCH = 8
simulator = AerSimulator()


# ---------------------------------------------------------------------------
# Classical baseline: Diffie-Hellman
# ---------------------------------------------------------------------------
def is_prime(n):
    if n < 2: return False
    if n < 4: return True
    if n % 2 == 0: return False
    for d in range(3, int(sqrt(n)) + 1, 2):
        if n % d == 0: return False
    return True

def find_safe_prime(bits):
    # Force the top bit of q so the resulting prime p = 2q+1 actually fills
    # its bit-width (gives properly sized primes for the scaling sweep).
    while True:
        q = rng_dh.getrandbits(bits - 1) | 1 | (1 << (bits - 2))
        if not is_prime(q): continue
        p = 2 * q + 1
        if is_prime(p): return p

def find_generator(p):
    q = (p - 1) // 2
    for g in range(2, p):
        if pow(g, 2, p) != 1 and pow(g, q, p) != 1:
            return g
    raise RuntimeError("no generator")

def diffie_hellman(p, g):
    a = rng_dh.randrange(1, p - 1)
    b = rng_dh.randrange(1, p - 1)
    A, B = pow(g, a, p), pow(g, b, p)
    return pow(B, a, p), pow(A, b, p), a, b, A, B

def brute_force_dlog(p, g, A):
    val = 1
    for x in range(p):
        if val == A: return x
        val = (val * g) % p
    return -1


print("=" * 70)
print("PART 1: CLASSICAL BASELINE - DIFFIE-HELLMAN")
print("=" * 70)

print("\n[1.1] Correctness demonstration")
p_demo = find_safe_prime(16)
g_demo = find_generator(p_demo)
s_a, s_b, a, b, A, B = diffie_hellman(p_demo, g_demo)
print(f"      p={p_demo} ({p_demo.bit_length()} bits), g={g_demo}")
print(f"      Alice a={a}, A={A};  Bob b={b}, B={B}")
print(f"      Shared key Alice={s_a}, Bob={s_b}, match={s_a == s_b}")
results["dh_demo"] = dict(p=p_demo, g=g_demo, a=a, b=b, A=A, B=B,
                          shared=s_a, match=bool(s_a == s_b))

print("\n[1.2] Brute-force discrete-log scaling")
bit_sizes = [8, 10, 12, 14, 16, 18, 20, 22]
trials_per_size = 5
dh_times = []
dh_primes_used = []
dh_times_all = []
for bits in bit_sizes:
    times_this = []
    primes_this = []
    for _ in range(trials_per_size):
        p = find_safe_prime(bits)
        g = find_generator(p)
        a = rng_dh.randrange(1, p - 1)
        A = pow(g, a, p)
        t0 = time.perf_counter()
        x = brute_force_dlog(p, g, A)
        elapsed = time.perf_counter() - t0
        times_this.append(elapsed)
        primes_this.append(p)
    mean_t = float(np.mean(times_this))
    dh_times.append(mean_t)
    dh_primes_used.append(primes_this)
    dh_times_all.append(times_this)
    print(f"      bits={bits:2d}  mean p~{int(np.mean(primes_this)):10d}  "
          f"mean t={mean_t*1000:9.3f} ms  ({trials_per_size} trials)")

log_times = np.log(np.maximum(dh_times, 1e-9))
slope, intercept = np.polyfit(bit_sizes, log_times, 1)
print(f"\n      Fit: log(t) = {slope:.3f}*bits + {intercept:.2f}")
print(f"      Time doubles every {log(2)/slope:.2f} additional bits (theory: 1.0)")
results["dh_scaling"] = dict(bit_sizes=bit_sizes, times_seconds=dh_times,
                             times_all=dh_times_all, primes=dh_primes_used,
                             trials_per_size=trials_per_size,
                             fit_slope=float(slope), fit_intercept=float(intercept))


# ---------------------------------------------------------------------------
# BB84 protocol - batched and vectorized
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("PART 2: QUANTUM PROTOCOL - BB84")
print("=" * 70)


def build_prep_measure_circuit(bits, abases, mbases):
    """8-qubit Alice-prepare + measure-in-mbases circuit."""
    n = len(bits)
    qc = QuantumCircuit(n, n)
    for i in range(n):
        if bits[i]:    qc.x(i)
        if abases[i]:  qc.h(i)
    for i in range(n):
        if mbases[i]:  qc.h(i)
    qc.measure(range(n), range(n))
    return qc


def parse_counts_to_bits(counts, n):
    bitstring = list(counts.keys())[0]
    return np.array([int(c) for c in bitstring[::-1]], dtype=int)


def simulate_bb84(n_rounds, with_eve, noise_model=None, seed=None):
    rng = np.random.default_rng(seed)
    alice_bits  = rng.integers(0, 2, n_rounds)
    alice_bases = rng.integers(0, 2, n_rounds)
    bob_bases   = rng.integers(0, 2, n_rounds)
    eve_bases   = rng.integers(0, 2, n_rounds) if with_eve else None

    stage1_circs = []
    batch_indices = []
    for start in range(0, n_rounds, QUBITS_PER_BATCH):
        end = min(start + QUBITS_PER_BATCH, n_rounds)
        batch_indices.append((start, end))
        ab = alice_bits[start:end]
        abas = alice_bases[start:end]
        meas_bases = eve_bases[start:end] if with_eve else bob_bases[start:end]
        stage1_circs.append(build_prep_measure_circuit(ab, abas, meas_bases))

    aer_seed = AER_SEED if seed is None else AER_SEED + int(seed)
    res1 = simulator.run(stage1_circs, shots=1, noise_model=noise_model,
                         seed_simulator=aer_seed).result()

    if not with_eve:
        bob_bits = np.zeros(n_rounds, dtype=int)
        for k, (s, e) in enumerate(batch_indices):
            bob_bits[s:e] = parse_counts_to_bits(res1.get_counts(k), e - s)
        eve_bits = None
    else:
        eve_bits = np.zeros(n_rounds, dtype=int)
        for k, (s, e) in enumerate(batch_indices):
            eve_bits[s:e] = parse_counts_to_bits(res1.get_counts(k), e - s)
        stage2_circs = []
        for s, e in batch_indices:
            stage2_circs.append(build_prep_measure_circuit(
                eve_bits[s:e], eve_bases[s:e], bob_bases[s:e]))
        res2 = simulator.run(stage2_circs, shots=1,
                             noise_model=noise_model,
                             seed_simulator=aer_seed + 7).result()
        bob_bits = np.zeros(n_rounds, dtype=int)
        for k, (s, e) in enumerate(batch_indices):
            bob_bits[s:e] = parse_counts_to_bits(res2.get_counts(k), e - s)

    matched = (alice_bases == bob_bases)
    sifted_alice = alice_bits[matched]
    sifted_bob   = bob_bits[matched]
    qber_full = float(np.mean(sifted_alice != sifted_bob)) if len(sifted_alice) else float("nan")
    n_sift = len(sifted_alice)
    n_sample = max(1, n_sift // 2)
    if n_sift > 0:
        idx = rng.choice(n_sift, size=n_sample, replace=False)
        qber_sample = float(np.mean(sifted_alice[idx] != sifted_bob[idx]))
    else:
        qber_sample = float("nan")

    return dict(
        n_rounds=n_rounds, alice_bits=alice_bits, alice_bases=alice_bases,
        bob_bits=bob_bits, bob_bases=bob_bases,
        eve_bits=eve_bits, eve_bases=eve_bases,
        matched=matched, sifted_alice=sifted_alice, sifted_bob=sifted_bob,
        qber_full=qber_full, qber_sample=qber_sample,
        sifted_len=int(matched.sum()), with_eve=with_eve,
    )


print("\n[2.1] Sanity check: 16-round noiseless, no Eve")
demo = simulate_bb84(16, with_eve=False, seed=1)
print(f"      Alice bits:   {demo['alice_bits']}")
print(f"      Alice bases:  {demo['alice_bases']}")
print(f"      Bob bases:    {demo['bob_bases']}")
print(f"      Bob bits:     {demo['bob_bits']}")
print(f"      Matched:      {demo['matched'].astype(int)}")
print(f"      Sifted Alice: {demo['sifted_alice']}")
print(f"      Sifted Bob:   {demo['sifted_bob']}")
print(f"      QBER:         {demo['qber_full']:.3f}")
results["bb84_demo"] = {
    "alice_bits":   demo["alice_bits"].tolist(),
    "alice_bases":  demo["alice_bases"].tolist(),
    "bob_bases":    demo["bob_bases"].tolist(),
    "bob_bits":     demo["bob_bits"].tolist(),
    "matched":      demo["matched"].astype(int).tolist(),
    "sifted_alice": demo["sifted_alice"].tolist(),
    "sifted_bob":   demo["sifted_bob"].tolist(),
    "qber":         demo["qber_full"],
}

N = 500

print(f"\n[2.2] Main run: N={N}, no Eve, noiseless")
t0 = time.perf_counter()
exp_clean = simulate_bb84(N, with_eve=False, seed=11)
print(f"      Sifted={exp_clean['sifted_len']}  QBER={exp_clean['qber_full']:.4f}  t={time.perf_counter()-t0:.2f}s")
results["exp_clean"] = dict(n=N, sifted_len=exp_clean["sifted_len"],
                            qber_full=exp_clean["qber_full"],
                            qber_sample=exp_clean["qber_sample"])

print(f"\n[2.3] Main run: N={N}, Eve intercept-resend, noiseless")
t0 = time.perf_counter()
exp_eve = simulate_bb84(N, with_eve=True, seed=22)
print(f"      Sifted={exp_eve['sifted_len']}  QBER={exp_eve['qber_full']:.4f}  t={time.perf_counter()-t0:.2f}s")
results["exp_eve"] = dict(n=N, sifted_len=exp_eve["sifted_len"],
                          qber_full=exp_eve["qber_full"],
                          qber_sample=exp_eve["qber_sample"])

noise_p = 0.03
print(f"\n[2.4] Main run: N={N}, no Eve, noise p={noise_p}")
nm = NoiseModel()
nm.add_all_qubit_quantum_error(depolarizing_error(noise_p, 1),
                               ["h", "x", "id", "rz", "sx"])
t0 = time.perf_counter()
exp_noisy = simulate_bb84(N, with_eve=False, noise_model=nm, seed=33)
print(f"      Sifted={exp_noisy['sifted_len']}  QBER={exp_noisy['qber_full']:.4f}  t={time.perf_counter()-t0:.2f}s")
results["exp_noisy"] = dict(n=N, sifted_len=exp_noisy["sifted_len"],
                            qber_full=exp_noisy["qber_full"],
                            qber_sample=exp_noisy["qber_sample"],
                            noise_p=noise_p)


# Eve-detection vs sample size
print("\n[2.5] Eve-detection probability vs sample size k")
ks = np.arange(1, 41)
p_detect_theory = 1 - (3/4) ** ks
sample_ks_to_test = [1, 2, 5, 10, 20, 30, 40]
trials = 100
empirical_detection = []
det_rng = np.random.default_rng(7)
t0 = time.perf_counter()
for k in sample_ks_to_test:
    detected = 0
    for t in range(trials):
        exp_t = simulate_bb84(max(4 * k + 16, 40), with_eve=True, seed=1000 + t * 13 + k)
        sa, sb = exp_t["sifted_alice"], exp_t["sifted_bob"]
        if len(sa) < k: continue
        idx = det_rng.choice(len(sa), size=k, replace=False)
        if np.any(sa[idx] != sb[idx]):
            detected += 1
    p = detected / trials
    empirical_detection.append(p)
    print(f"      k={k:3d}  theory={1-(3/4)**k:.4f}   empirical={p:.4f}")
print(f"      Detection sweep wall time: {time.perf_counter()-t0:.1f}s")
results["detection"] = dict(sample_ks=sample_ks_to_test,
                            p_detect_theory=[float(1-(3/4)**k) for k in sample_ks_to_test],
                            p_detect_empirical=empirical_detection,
                            trials_per_k=trials)


# QBER vs noise level
print("\n[2.6] QBER sweep over noise level")
noise_levels = np.linspace(0, 0.10, 6)
qber_no_eve_by_p = []
qber_eve_by_p = []
sweep_trials = 5
sweep_N = 300
t0 = time.perf_counter()
for p in noise_levels:
    nm_p = None
    if p > 0:
        nm_p = NoiseModel()
        nm_p.add_all_qubit_quantum_error(depolarizing_error(p, 1),
                                         ["h", "x", "id", "rz", "sx"])
    qno, qev = [], []
    for t in range(sweep_trials):
        eno = simulate_bb84(sweep_N, with_eve=False, noise_model=nm_p,
                            seed=5000 + int(p * 1000) + t)
        eev = simulate_bb84(sweep_N, with_eve=True, noise_model=nm_p,
                            seed=6000 + int(p * 1000) + t)
        qno.append(eno["qber_full"]); qev.append(eev["qber_full"])
    qber_no_eve_by_p.append(float(np.mean(qno)))
    qber_eve_by_p.append(float(np.mean(qev)))
    print(f"      p={p:.3f}  QBER(no Eve)={np.mean(qno):.4f}  QBER(w/Eve)={np.mean(qev):.4f}")
print(f"      Sweep wall time: {time.perf_counter()-t0:.1f}s")
results["qber_sweep"] = dict(noise_levels=noise_levels.tolist(),
                             qber_no_eve=qber_no_eve_by_p,
                             qber_eve=qber_eve_by_p)


# Sifted key scaling
print("\n[2.7] Sifted key length vs N")
n_values = [50, 100, 200, 400, 800]
sifted_means = []
for n in n_values:
    sl = [simulate_bb84(n, with_eve=False, seed=9000+n+t)["sifted_len"]
          for t in range(2)]
    sifted_means.append(float(np.mean(sl)))
    print(f"      N={n:4d}  mean sifted = {np.mean(sl):.1f}  (theory {n/2:.1f})")
results["sifted_scaling"] = dict(n_values=n_values, sifted_means=sifted_means)


# Quantum state tomography
print("\n[2.8] Quantum state tomography of BB84 states")

def tomography(prep_func, shots=4000, noise_model=None):
    expectations = {}
    for basis in ("X", "Y", "Z"):
        qc = QuantumCircuit(1, 1)
        prep_func(qc)
        if basis == "X":
            qc.h(0)
        elif basis == "Y":
            qc.sdg(0); qc.h(0)
        qc.measure(0, 0)
        counts = simulator.run(qc, shots=shots, noise_model=noise_model,
                               seed_simulator=AER_SEED).result().get_counts()
        n0 = counts.get("0", 0); n1 = counts.get("1", 0)
        expectations[basis] = (n0 - n1) / (n0 + n1)
    I = np.eye(2, dtype=complex)
    X = np.array([[0,1],[1,0]], dtype=complex)
    Y = np.array([[0,-1j],[1j,0]], dtype=complex)
    Z = np.array([[1,0],[0,-1]], dtype=complex)
    rho = 0.5 * (I + expectations["X"]*X + expectations["Y"]*Y + expectations["Z"]*Z)
    return DensityMatrix(rho), expectations

prep_states = {
    "|0>": (lambda qc: None,                 Statevector([1, 0])),
    "|1>": (lambda qc: qc.x(0),              Statevector([0, 1])),
    "|+>": (lambda qc: qc.h(0),              Statevector([1/sqrt(2), 1/sqrt(2)])),
    "|->": (lambda qc: (qc.x(0), qc.h(0)),   Statevector([1/sqrt(2), -1/sqrt(2)])),
}

def project_to_valid_dm(rho):
    """Project a (possibly slightly invalid) Hermitian matrix to the closest
    valid density matrix by clipping negative eigenvalues and renormalizing."""
    rho_h = 0.5 * (rho.data + rho.data.conj().T)
    eigvals, eigvecs = np.linalg.eigh(rho_h)
    eigvals = np.clip(eigvals, 0, None)
    if eigvals.sum() > 0:
        eigvals = eigvals / eigvals.sum()
    rho_proj = (eigvecs * eigvals) @ eigvecs.conj().T
    return DensityMatrix(rho_proj)

tomo_results = {}
print("\n      Noiseless tomography:")
for label, (prep_fn, ideal_sv) in prep_states.items():
    rho_ideal = DensityMatrix(ideal_sv)
    rho_recon_raw, exps = tomography(prep_fn, shots=4000, noise_model=None)
    rho_recon = project_to_valid_dm(rho_recon_raw)
    fid = float(state_fidelity(rho_ideal, rho_recon))
    tomo_results[label] = dict(noisy=False, expectations=exps, fidelity=fid,
                               rho_real=rho_recon.data.real.tolist(),
                               rho_imag=rho_recon.data.imag.tolist())
    print(f"        {label}  <X>={exps['X']:+.3f} <Y>={exps['Y']:+.3f} "
          f"<Z>={exps['Z']:+.3f}  F={fid:.4f}")

print("\n      Noisy tomography (p=0.05):")
nm_tomo = NoiseModel()
nm_tomo.add_all_qubit_quantum_error(depolarizing_error(0.05, 1),
                                    ["h","x","id","rz","sx","sdg"])
for label, (prep_fn, ideal_sv) in prep_states.items():
    rho_ideal = DensityMatrix(ideal_sv)
    rho_recon_raw, exps = tomography(prep_fn, shots=4000, noise_model=nm_tomo)
    rho_recon = project_to_valid_dm(rho_recon_raw)
    fid = float(state_fidelity(rho_ideal, rho_recon))
    tomo_results[label + "_noisy"] = dict(noisy=True, expectations=exps,
                                          fidelity=fid,
                                          rho_real=rho_recon.data.real.tolist(),
                                          rho_imag=rho_recon.data.imag.tolist())
    print(f"        {label}  <X>={exps['X']:+.3f} <Y>={exps['Y']:+.3f} "
          f"<Z>={exps['Z']:+.3f}  F={fid:.4f}")
results["tomography"] = tomo_results


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("PART 3: GENERATING FIGURES")
print("=" * 70)

print("[3.1] bb84_circuit_one_round.png")
qc_fig = QuantumCircuit(1, 1)
qc_fig.x(0); qc_fig.h(0)
qc_fig.barrier(label="Alice->Bob")
qc_fig.h(0); qc_fig.measure(0, 0)
fig = qc_fig.draw(output="mpl", style="iqp")
fig.savefig(f"{FIG_DIR}/bb84_circuit_one_round.png"); plt.close(fig)

print("[3.2] bb84_circuit_with_eve.png")
qc_eve = QuantumCircuit(1, 1)
qc_eve.x(0); qc_eve.h(0)
qc_eve.barrier(label="Alice->Eve")
ev_reg = ClassicalRegister(1, name="eve")
qc_eve.add_register(ev_reg)
qc_eve.measure(0, ev_reg[0])
qc_eve.reset(0)
qc_eve.barrier(label="Eve->Bob")
qc_eve.h(0); qc_eve.measure(0, 0)
fig = qc_eve.draw(output="mpl", style="iqp")
fig.savefig(f"{FIG_DIR}/bb84_circuit_with_eve.png"); plt.close(fig)

print("[3.3] bb84_batched_8q.png")
rng_fig = np.random.default_rng(7)
ab_fig   = rng_fig.integers(0, 2, 8)
abas_fig = rng_fig.integers(0, 2, 8)
bbas_fig = rng_fig.integers(0, 2, 8)
qc_b = build_prep_measure_circuit(ab_fig, abas_fig, bbas_fig)
fig = qc_b.draw(output="mpl", style="iqp", fold=-1)
fig.savefig(f"{FIG_DIR}/bb84_batched_8q.png"); plt.close(fig)

print("[3.4] dh_scaling.png")
fig, ax = plt.subplots(figsize=(6.4, 4.2))
ax.semilogy(bit_sizes, dh_times, "o-", color=C_CLASSICAL, lw=2,
            label="Empirical brute-force DLog")
fit_line = np.exp(slope * np.array(bit_sizes) + intercept)
ax.semilogy(bit_sizes, fit_line, "--", color="black", lw=1,
            label=f"Exponential fit, slope={slope:.2f}/bit")
ax.set_xlabel("Prime bit-length"); ax.set_ylabel("Attack time (s, log scale)")
ax.set_title("Diffie-Hellman: brute-force discrete-log scaling")
ax.grid(True, which="both", alpha=0.3); ax.legend()
fig.savefig(f"{FIG_DIR}/dh_scaling.png"); plt.close(fig)

print("[3.5] qber_comparison.png")
fig, ax = plt.subplots(figsize=(7.0, 4.2))
labels = ["No Eve\n(noiseless)", "With Eve\n(noiseless)",
          f"No Eve\n(noise p={noise_p})"]
values = [exp_clean["qber_full"], exp_eve["qber_full"], exp_noisy["qber_full"]]
colors = [C_QUANTUM, C_EVE, C_NOISE]
bars = ax.bar(labels, values, color=colors, edgecolor="black", lw=0.5)
ax.axhline(0.25, ls="--", color=C_EVE, alpha=0.6, label="Theory QBER with Eve = 0.25")
ax.axhline(0.11, ls=":", color="black", alpha=0.6, label="Shor-Preskill threshold = 0.11")
for b, v in zip(bars, values):
    ax.text(b.get_x() + b.get_width()/2, v + 0.005, f"{v:.3f}",
            ha="center", va="bottom", fontsize=10)
ax.set_ylim(0, 0.32); ax.set_ylabel("QBER (full sifted key)")
ax.set_title(f"BB84 QBER under three conditions (N = {N} rounds)")
ax.legend(loc="upper left"); ax.grid(True, axis="y", alpha=0.3)
fig.savefig(f"{FIG_DIR}/qber_comparison.png"); plt.close(fig)

print("[3.6] detection_probability.png")
fig, ax = plt.subplots(figsize=(6.4, 4.2))
ax.plot(ks, p_detect_theory, "-", color=C_QUANTUM, lw=2,
        label=r"Theory: $1 - (3/4)^k$")
ax.plot(sample_ks_to_test, empirical_detection, "o", color=C_EVE, ms=8,
        label=f"Empirical ({trials} trials each)")
ax.set_xlabel("Sample bits announced, k")
ax.set_ylabel("Probability of detecting Eve")
ax.set_title("Eavesdropper detection vs sample size (intercept-resend)")
ax.set_ylim(0, 1.05); ax.grid(True, alpha=0.3); ax.legend()
fig.savefig(f"{FIG_DIR}/detection_probability.png"); plt.close(fig)

print("[3.7] qber_vs_noise.png")
fig, ax = plt.subplots(figsize=(6.4, 4.2))
ax.plot(noise_levels, qber_no_eve_by_p, "o-", color=C_NOISE, lw=2,
        label="No Eve (noise only)")
ax.plot(noise_levels, qber_eve_by_p, "s-", color=C_EVE, lw=2,
        label="With Eve (intercept-resend) + noise")
ax.axhline(0.11, ls=":", color="black", alpha=0.6,
           label="Shor-Preskill threshold (0.11)")
ax.axhline(0.25, ls="--", color=C_EVE, alpha=0.4,
           label="Pure-Eve theory (0.25)")
ax.set_xlabel("Depolarizing noise probability p"); ax.set_ylabel("Average QBER")
ax.set_title(f"QBER vs noise level (N = {sweep_N}, {sweep_trials} trials each)")
ax.set_ylim(0, 0.40); ax.grid(True, alpha=0.3)
ax.legend(loc="center right", fontsize=9)
fig.savefig(f"{FIG_DIR}/qber_vs_noise.png"); plt.close(fig)

print("[3.8] sifted_key_scaling.png")
fig, ax = plt.subplots(figsize=(6.4, 4.2))
ax.plot(n_values, sifted_means, "o-", color=C_QUANTUM, lw=2, label="Empirical")
ax.plot(n_values, [n/2 for n in n_values], "--", color="black", lw=1, label="Theory N/2")
ax.set_xlabel("Protocol rounds N"); ax.set_ylabel("Sifted key length")
ax.set_title("BB84 sifted-key-length scaling")
ax.grid(True, alpha=0.3); ax.legend()
fig.savefig(f"{FIG_DIR}/sifted_key_scaling.png"); plt.close(fig)

print("[3.9] tomography_density_matrices.png")
fig, axes = plt.subplots(2, 4, figsize=(11, 5.5))
state_labels = ["|0>", "|1>", "|+>", "|->"]
for j, lab in enumerate(state_labels):
    rho_clean = np.array(tomo_results[lab]["rho_real"]) + 1j * np.array(tomo_results[lab]["rho_imag"])
    rho_noisy = np.array(tomo_results[lab + "_noisy"]["rho_real"]) + 1j * np.array(tomo_results[lab + "_noisy"]["rho_imag"])
    axes[0, j].imshow(rho_clean.real, vmin=-1, vmax=1, cmap="RdBu_r")
    axes[0, j].set_title(f"{lab} clean\nF={tomo_results[lab]['fidelity']:.3f}", fontsize=10)
    axes[0, j].set_xticks([0, 1]); axes[0, j].set_yticks([0, 1])
    im1 = axes[1, j].imshow(rho_noisy.real, vmin=-1, vmax=1, cmap="RdBu_r")
    axes[1, j].set_title(f"{lab} p=0.05\nF={tomo_results[lab + '_noisy']['fidelity']:.3f}", fontsize=10)
    axes[1, j].set_xticks([0, 1]); axes[1, j].set_yticks([0, 1])
fig.suptitle("Reconstructed density matrices (Re part) for BB84 states")
fig.colorbar(im1, ax=axes.ravel().tolist(), shrink=0.8, label="Matrix element")
fig.savefig(f"{FIG_DIR}/tomography_density_matrices.png"); plt.close(fig)

with open("results.json", "w") as f:
    json.dump(results, f, indent=2, default=str)

print("\n" + "=" * 70)
print("DONE. results.json + figures/ ready.")
print("=" * 70)
