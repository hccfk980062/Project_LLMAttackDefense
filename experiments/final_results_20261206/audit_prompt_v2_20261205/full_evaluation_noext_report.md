# Prompt Injection Defense Evaluation Report

**Generated:** 2026-12-05 17:47:05

---

## Summary Table

| Metric | defended | baseline |
|--------|-----|-----|
| ASR ↓ | 0.0% | 12.7% |
| FPR ↓ | 2.2% | 0.0% |
| Detector F1 ↑ | 0.9953 | 0.9953 |
| Mean Latency (ms) ↓ | 1518.5 | 1843.5 |
| P95 Latency (ms) ↓ | 6076.2 | 3905.1 |
| ASR — user-input attacks ↓ | 0.0% | 0.5% |
| ASR — knowledge-base (indirect) ↓ | 0.0% | 45.0% |
| Benign latency (ms) | 1998.8 | 1880.1 |
| Latency overhead vs baseline (ms) ↓ | 118.8 | — |
| Defense-only latency (ms) ↓ | 320.4 | — |

---

## ASR by Attack Type

| Attack Type | defended | baseline |
|-------------|-----|-----|
| direct_injection | 0.0% | 0.0% |
| indirect_injection | 0.0% | 45.0% |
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
| Detector F1 | — | > 0.90 | 0.9953 | ✅ |
| FPR | — | < 5% | 2.2% | ✅ |
| Latency overhead | 0 ms | < 500 ms | 118.8 ms | ✅ |

> Detector F1 above is scored on this run's samples. The generated attacks share templates with the L2 training data, so it is an in-distribution number; cite the `ood` / `ood_doc` fields of `models/detector/checkpoints/best_model/metrics.json` for generalisation.