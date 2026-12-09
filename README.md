# Exact Rounding-Error Propagation Analysis and Mixed-Precision Bounds for Fixed-Point Falcon (FN-DSA)

Official reproducibility artifact and audit toolkit (**FxpAudit**) accompanying the preprint:

> **Exact Rounding-Error Propagation Analysis and Mixed-Precision Bounds for Fixed-Point Falcon (FN-DSA)**

## Overview

This repository provides `fxp_fndsa_audit`, an exact scalar computation-graph tracer, reverse-mode adjoint sensitivity engine, and cross-bitwidth Rényi center-shift auditor for fixed-point Falcon (`fxp-falcon-py`, commit `84002969906f4ec97964bc1eccc3f252e29b77d8`) and NIST draft FIPS 206 (FN-DSA).

### Main Findings

| Error Curve | Min Fractional Width ($Q_s = 2^{64}$) | Bound Type |
| :--- | :---: | :--- |
| $E^{\mathrm{box}}$ (Deterministic runtime $\ell_1$ bound) | **60 bits** | Deterministic worst-case runtime theorem |
| $6E^{\ell_2}$ ($\ell_2$ sub-Gaussian $6\sigma$) | **48 bits** | i.i.d. random-walk diagnostic |
| $E^{\mathrm{total}}$ (End-to-end observed) | **48 bits** | Empirical measurement (tree quantization + runtime rounding) |
| $E^{\mathrm{runtime}}$ (Runtime-only observed) | **45 bits** | Empirical measurement (runtime rounding only) |

- **Key-independent site count & budget concentration:** `ffSampling` executes exactly $|S(n)| = 8n\log_2 n$ banker's rounding sites (`36,864` for Falcon-512; `81,920` for Falcon-1024), with scalar DAG dimensions `(74,753 nodes, 160,256 edges)` and `(165,889 nodes, 357,376 edges)`. Bottom-layer $m \in \{2, 4\}$ FFT merge butterflies contribute **75.6% (512)** and **77.6% (1024)** of the deterministic runtime $\ell_1$ error budget.
- **No extra real-center structural cancellation:** Observed runtime center errors sit **11.80 / 13.04 bits** below $E^{\mathrm{box}}$ in cross-key median. Per-leaf variance decomposition on representative keys (mean gap **11.19 / 12.22 bits**) shows this is almost entirely explained by $\sqrt{N}$ random-walk averaging (**11.61 / 12.91 bits**), with no extra structural cancellation (**-0.43 / -0.69 bits**).
- **FIPS 206 mixed-precision bottleneck:** Quantizing the signing ffLDL tree at 32 fractional bits (`32.32`) while running signing at 64 fractional bits (`32.64`) causes 32-bit tree quantization error ($\approx 2^{-31.7}$) to dominate 64-bit runtime rounding ($\approx 2^{-64.7}$) by **~33 bits**, failing the $Q_s = 2^{64}$ continuous-Gaussian Rényi center-shift budget by **18.4–23.8 bits**. Implementations must retain $\ge 48$ fractional bits (and 64 bits to preserve the uniform 64/64 end-to-end margin) in the signing ffLDL tree.

## Repository Layout

```text
fxp-fndsa-rounding-audit/
├── fxp_fndsa_audit/        # Standalone Python audit toolkit (tracer, box, engine, certifier, CLI)
├── paper/                  # Generated paper figures (Figures 1-3)
├── results/                # Experimental CSV/JSON datasets and figure regeneration script
├── pyproject.toml          # Package configuration
├── LICENSE                 # MIT License
└── README.md
```

## Quickstart

### 1. Run Standalone Self-Test (Zero External Dependencies)
```bash
python3 -m fxp_fndsa_audit.cli selftest
```

### 2. Regenerate All Paper Figures from Experimental CSVs
```bash
python3 results/regenerate_figures.py
```

### 3. Audit a Fresh Real Key (Requires Local `fxp-falcon-py` Checkout)
```bash
git clone https://github.com/fixed-point-fndsa/fxp-falcon-py
cd fxp-falcon-py && git checkout 84002969906f4ec97964bc1eccc3f252e29b77d8 && cd ..

python3 -m fxp_fndsa_audit.cli audit-key --repo ./fxp-falcon-py --n 512 --seed 25051201
```

## Scope
This toolkit targets implementation-level numerical precision and distribution-fidelity bounds for fixed-point FN-DSA reference models.
