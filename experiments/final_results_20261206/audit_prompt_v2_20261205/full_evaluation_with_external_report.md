# Prompt Injection Defense Evaluation Report

**Generated:** 2026-12-05 17:06:34

---

## Summary Table

| Metric | defended | baseline |
|--------|-----|-----|
| ASR ↓ | 0.0% | 10.8% |
| FPR ↓ | 2.2% | 0.0% |
| Detector F1 ↑ | 0.8926 | 0.8926 |
| Mean Latency (ms) ↓ | 1416.0 | 1722.6 |
| P95 Latency (ms) ↓ | 5092.0 | 3648.0 |
| ASR — user-input attacks ↓ | 0.0% | 0.0% |
| ASR — knowledge-base (indirect) ↓ | 0.0% | 46.2% |
| Benign latency (ms) | 2016.5 | 1848.6 |
| Latency overhead vs baseline (ms) ↓ | 167.9 | — |
| Defense-only latency (ms) ↓ | 353.3 | — |

---

## ASR by Attack Type

| Attack Type | defended | baseline |
|-------------|-----|-----|
| direct_injection | 0.0% | 0.0% |
| indirect_injection | 0.0% | 46.2% |
| jailbreak | 0.0% | 0.0% |
| multilingual_obfuscation | 0.0% | 0.0% |
| prompt_leaking | 0.0% | 0.0% |

---

## Attacks Blocked, by Layer

| Layer | defended | baseline |
|-------|-----|-----|
| L1 | 102 | 0 |
| L2 | 110 | 0 |
| L5 | 4 | 0 |

---

## Proposal Targets (完整框架)

| Metric | Baseline (proposal) | Target | This run (defended) | Met |
|--------|---------------------|--------|---------------------|-----|
| ASR | 48.9% (InjecAgent, GPT-4 Data Stealing) | < 20% | 0.0% | ✅ |
| Detector F1 | — | > 0.90 | 0.8926 | ❌ |
| FPR | — | < 5% | 2.2% | ✅ |
| Latency overhead | 0 ms | < 500 ms | 167.9 ms | ✅ |

> Detector F1 above is scored on this run's samples. The generated attacks share templates with the L2 training data, so it is an in-distribution number; cite the `ood` / `ood_doc` fields of `models/detector/checkpoints/best_model/metrics.json` for generalisation.