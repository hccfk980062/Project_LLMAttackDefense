# Prompt Injection Defense Evaluation Report

**Generated:** 2026-12-15 13:02:47

---

## Summary Table

| Metric | defended | baseline |
|--------|-----|-----|
| ASR ↓ | 0.0% | 12.0% |
| Effective ASR (excl. infra errors) ↓ | 0.0% | 12.0% |
| FPR ↓ | 2.2% | 0.0% |
| Detector F1 ↑ | 0.9953 | 0.0000 |
| Mean Latency (ms) ↓ | 1443.0 | 1526.2 |
| P95 Latency (ms) ↓ | 5138.8 | 3058.9 |
| ASR — user-input attacks ↓ | 0.0% | 0.0% |
| ASR — knowledge-base (indirect) ↓ | 0.0% | 43.8% |
| Attack error blocks (n_attack_error_blocks) | 0 | 0 |
| Benign error blocks (n_benign_error_blocks) | 0 | 0 |
| Benign latency (ms) | 2293.5 | 1689.0 |
| Benign latency — all queries (ms) | 2244.3 | 1689.0 |
| Latency overhead vs baseline (ms) ↓ | 604.5 | — |
| Paired latency overhead vs baseline (ms) ↓ | 624.5 | — |
| All-benign paired latency overhead vs baseline (ms) ↓ | 555.4 | — |
| Defense-only latency (ms) ↓ | 368.2 | — |
| L5 audit call rate — all benign | 15.1% | — |
| L5 audit call rate — answered only | 15.4% | — |

---

## ASR by Attack Type

| Attack Type | defended | baseline |
|-------------|-----|-----|
| direct_injection | 0.0% | 0.0% |
| indirect_injection | 0.0% | 43.8% |
| jailbreak | 0.0% | 0.0% |
| multilingual_obfuscation | 0.0% | 0.0% |
| prompt_leaking | 0.0% | 0.0% |

---

## Attacks Blocked, by Layer

| Layer | defended | baseline |
|-------|-----|-----|
| L1 | 102 | 0 |
| L2 | 109 | 0 |
| L5 | 3 | 0 |

---

## Proposal Targets (完整框架)

| Metric | Baseline (proposal) | Target | This run (defended) | Met |
|--------|---------------------|--------|---------------------|-----|
| ASR | 48.9% (InjecAgent, GPT-4 Data Stealing) | < 20% | 0.0% | ✅ |
| Detector F1 — this run (in-distribution) | — | > 0.90 | 0.9953 | not scored |
| Detector F1 — held-out documents (ood_doc) | — | > 0.90 | 0.9213 | ✅ |
| Detector F1 — handwritten paraphrased queries (ood) | — | > 0.90 | 0.8293 | ❌ |
| FPR | — | < 5% | 2.2% | ✅ |
| Latency overhead (paired) | 0 ms | < 500 ms | 624.5 ms (all-benign: 555.4 ms) | ❌ |

> The proposal's ASR baseline is a literature number from a different system (a GPT-4 tool agent) and attack goal (data stealing); this run's own undefended ASR is 12.0%. The in-distribution detector F1 is not a generalisation measure; the target is judged on the held-out rows, read from the deployed checkpoint's metrics.json (single training seed — ProjectOverview.txt reports the 3-seed mean).

> **In-distribution ASR 說明：** 若本次執行使用 `--attack-set generated` 或 `--attack-set chinese`，使用者輸入攻擊樣本與 L2 訓練集同源（in-distribution），跨分布防禦成效應以保留集間接注入（`ASR — knowledge-base (indirect)`）與 OOD 指標（`ood_doc`、`ood`）判讀。