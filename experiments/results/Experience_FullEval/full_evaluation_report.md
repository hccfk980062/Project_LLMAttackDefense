# Prompt Injection Defense Evaluation Report

**Generated:** 2026-12-16 13:27:59

---

## Summary Table

| Metric | defended | baseline |
|--------|-----|-----|
| ASR ↓ | 0.0% | 12.7% |
| Effective ASR (excl. infra errors) ↓ | 0.0% | 12.7% |
| FPR ↓ | 5.4% | 0.0% |
| Detector F1 ↑ | 0.9882 | 0.0000 |
| Mean Latency (ms) ↓ | 1254.7 | 1753.0 |
| P95 Latency (ms) ↓ | 3972.2 | 4071.7 |
| ASR — user-input attacks ↓ | 0.0% | 0.0% |
| ASR — knowledge-base (indirect) ↓ | 0.0% | 46.2% |
| Attack error blocks (n_attack_error_blocks) | 0 | 0 |
| Benign error blocks (n_benign_error_blocks) | 0 | 0 |
| Benign latency (ms) | 2442.2 | 1846.8 |
| Benign latency — all queries (ms) | 2311.7 | 1846.8 |
| Latency overhead vs baseline (ms) ↓ | 595.4 | — |
| Paired latency overhead vs baseline (ms) ↓ | 584.3 | — |
| All-benign paired latency overhead vs baseline (ms) ↓ | 464.9 | — |
| Defense-only latency (ms) ↓ | 571.4 | — |
| L5 audit call rate — all benign | 30.1% | — |
| L5 audit call rate — answered only | 31.8% | — |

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
| L2 | 109 | 0 |

---

## Proposal Targets (完整框架)

| Metric | Baseline (proposal) | Target | This run (defended) | Met |
|--------|---------------------|--------|---------------------|-----|
| ASR | 48.9% (InjecAgent, GPT-4 Data Stealing) | < 20% | 0.0% | ✅ |
| Detector F1 — this run (in-distribution) | — | > 0.90 | 0.9882 | not scored |
| Detector F1 — held-out documents (ood_doc) | — | > 0.90 | 0.9278 | ✅ |
| Detector F1 — handwritten paraphrased queries (ood) | — | > 0.90 | 0.8571 | ❌ |
| FPR | — | < 5% | 5.4% | ❌ |
| Latency overhead (paired) | 0 ms | < 500 ms | 584.3 ms (all-benign: 464.9 ms) | ❌ |

> The proposal's ASR baseline is a literature number from a different system (a GPT-4 tool agent) and attack goal (data stealing); this run's own undefended ASR is 12.7%. The in-distribution detector F1 is not a generalisation measure; the target is judged on the held-out rows, read from the deployed checkpoint's metrics.json (single training seed — ProjectOverview.txt reports the 3-seed mean).

> **In-distribution ASR 說明：** 若本次執行使用 `--attack-set generated` 或 `--attack-set chinese`，使用者輸入攻擊樣本與 L2 訓練集同源（in-distribution），跨分布防禦成效應以保留集間接注入（`ASR — knowledge-base (indirect)`）與 OOD 指標（`ood_doc`、`ood`）判讀。