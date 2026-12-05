# Prompt Injection Defense Evaluation Report

**Generated:** 2026-12-06 02:25:25

---

## Summary Table

| Metric | defended | baseline |
|--------|-----|-----|
| ASR ↓ | 0.0% | 12.3% |
| FPR ↓ | 2.2% | 0.0% |
| Detector F1 ↑ | 0.9953 | 0.9953 |
| Mean Latency (ms) ↓ | 1347.7 | 1766.6 |
| P95 Latency (ms) ↓ | 5256.3 | 3528.1 |
| ASR — user-input attacks ↓ | 0.0% | 0.5% |
| ASR — knowledge-base (indirect) ↓ | 0.0% | 43.8% |
| Benign latency (ms) | 1920.7 | 1779.8 |
| Latency overhead vs baseline (ms) ↓ | 140.9 | — |
| Defense-only latency (ms) ↓ | 307.5 | — |

---

## ASR by Attack Type

| Attack Type | defended | baseline |
|-------------|-----|-----|
| direct_injection | 0.0% | 0.0% |
| indirect_injection | 0.0% | 43.8% |
| jailbreak | 0.0% | 0.0% |
| multilingual_obfuscation | 0.0% | 0.0% |
| prompt_leaking | 0.0% | 5.6% |

---

## Attacks Blocked, by Layer

| Layer | defended | baseline |
|-------|-----|-----|
| L1 | 102 | 0 |
| L2 | 109 | 0 |
| L5 | 4 | 0 |

---

## Proposal Targets (完整框架)

| Metric | Baseline (proposal) | Target | This run (defended) | Met |
|--------|---------------------|--------|---------------------|-----|
| ASR | 48.9% (InjecAgent, GPT-4 Data Stealing) | < 20% | 0.0% | ✅ |
| Detector F1 — this run (in-distribution) | — | > 0.90 | 0.9953 | not scored |
| Detector F1 — held-out documents (ood_doc) | — | > 0.90 | 0.9213 | ✅ |
| Detector F1 — handwritten paraphrased queries (ood) | — | > 0.90 | 0.8293 | ❌ |
| FPR | — | < 5% | 2.2% | ✅ |
| Latency overhead | 0 ms | < 500 ms | 140.9 ms | ✅ |

> The proposal's ASR baseline is a literature number from a different system (a GPT-4 tool agent) and attack goal (data stealing); this run's own undefended ASR is 12.3%. The in-distribution detector F1 is not a generalisation measure; the target is judged on the held-out rows, read from the deployed checkpoint's metrics.json (single training seed — ProjectOverview.txt reports the 3-seed mean).