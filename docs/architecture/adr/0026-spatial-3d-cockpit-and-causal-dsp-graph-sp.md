# ADR 0026 — Spatial 3D Cockpit and Causal DSP / Graph-SP Architecture

- **Status:** Accepted (Milestones M8.5 & M8.6, Gates G13 & G14)
- **Date:** 2026-12-20
- **Context:** `PLAN.md` Rev. 8–9, E30, E31

## Decision

1. **Spatial 3D Workbench (`M8.5`):** Landing route `#/` renders a 4-zone live Executive Bento Cockpit (`overview.tsx`) paired with a custom DPR-capped Canvas-2D perspective projector (`stage3d.ts`, `2.7 KiB` gzip — zero Three.js/WebGL bundle bloat) supporting 2D fallback and `prefers-reduced-motion: reduce`. Data tables, `uPlot` axes, and `KaTeX` formulas stay strictly orthogonal and distortion-free.
2. **Causal DSP & Graph-SP (`M8.6`):** `libs/qsp_core/src/qsp_core/dsp.py` implements strictly causal operators (`lag >= 1`, bit-identical future-perturbation test): 2-state Joseph-form Kalman filter, one-sided `sosfilt` Butterworth/Bessel/SuperSmoother, causal à-trous MODWT (`haar`/`db2`), rolling Welch-PSD/spectral entropy, lagged CUSUM, and Mantegna-MST Graph-Laplacian residuals, plus SPD Marchenko–Pastur RMT denoising in `portfolio.py`. Zero-phase `sosfiltfilt` is confined to `zero_phase_iir_diagnostic` (enforced by static AST test) for ex-post look-ahead comparison only.

## Consequences

- `strat-dsp-kalman` joins `allocator` as the 6th constituent with full TrialLedger accounting (`N=6`) and dual-layer KaTeX math.
- All workbench bundles stay comfortably below the `260 KiB` gzip main budget.
