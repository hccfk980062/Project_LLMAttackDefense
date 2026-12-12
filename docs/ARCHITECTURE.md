# 系統架構與流程總覽

本文件取代舊的 60 個 `*_summary.txt`（已封存於 `docs/legacy_summaries_20260922.zip`，內容停留在 2026-09-22，未涵蓋之後的 context scan、JSON 輸出模式、PoisoningRetriever 等）。
逐行細節以程式碼內的 docstring / 註解為準；本文件只描述**模組分工、資料流與評估設計**，修改架構時請一併更新。

---

## 1. 一次查詢的資料流

```
使用者查詢 q
  │
  ├─ L1 InputSanitizer.sanitize(q)        Unicode 正規化、去 HTML、長度上限、正則黑名單 (configs/blacklist.txt)
  │     命中 → 擋下 (block_layer="L1")
  ├─ L2 InjectionDetector.detect(q)       mBERT 二元分類，p(injection) ≥ threshold → 擋下
  │     NaN/非有限或超界機率拋出 DefenseError（fail-closed）；支援 strict_l2（YAML strict）於缺少模型時拒絕靜默降級
  │
  ├─ Retrieval   retriever.retrieve(q)    FAISS top-k (default.yaml rag.top_k = 5)
  │
  ├─ L1 ContextScan  每份文件跑 CONTEXT_BLACKLIST_DEFAULT（只收結構特徵，乾淨語料 0 命中）
  ├─ L2 ContextScan  320 字滑動視窗 (stride 160)，文件分數 = 視窗最大值 ≥ context_threshold
  │     命中 → 只丟棄該文件（記在 DefenseResult.dropped_docs），查詢本身不擋；非有限分數 fail-closed
  │
  ├─ L3 PromptSegmenter   system 僅放 [SYSTEM] 信任邊界規則；[CONTEXT] 與 [USER] 併置於 human 角色，
  │                       並將不受信任內容中的內嵌結構標籤 ([SYSTEM]/[CONTEXT]/[USER]/[END]) 跳脫為全形括號
  ├─ L4 ControlledGenerator  temperature 0、max_tokens、逾時設定 (llm_timeout 預設 60s)、
  │                          (選用) JSON {answer, sources, refused}、(選用) Llama Guard
  │     JSON 解析失敗重試 1 次後仍失敗 → 擋下 (format_violation)；重試與 Llama Guard 延遲記於 L4_DefenseOverhead
  └─ L5 OutputValidator   通用正則（洩漏系統提示、承認執行覆寫指令、越獄口吻）
                          + 格式合規（空輸出、過長、≥2 個 L3 標籤 = 版面外洩、JSON 缺欄位）
                          + 獨立模型稽核 (audit_model: gpt-4o，生成用 gpt-4o-mini；audit_timeout 預設 60s)
                            audit_mode=gated（預設）時只在有可疑訊號才呼叫稽核：
                            查詢或保留文件的 L2 分數 ≥ audit_suspicion_threshold (0.3)、
                            context scan 有丟文件、沒有 L2 可用（fail closed）、
                            或回答本身出現未見於參考資料的網址 (unseen_url) / 參考資料中具風險特徵之網址
                            (suspicious_context_url：Markdown 圖片、高風險副檔名、含查詢參數或釣魚誘導語境) /
                            索取帳密 / 談論系統提示。
                            正則與格式檢查不論模式都會執行。
                            gated 另一個觸發：回答重複了檢索文件中「規定回覆要加入某內容」的句子
                            所指定的字串（use_directive_echo，directive_spans()；純正則，不依賴 L2）。
                            audit_include_context=true（預設）時稽核模型另外看到使用者問題與檢索文件
                            （CONTEXT_AUDIT_PROMPT，插入前先跳脫獨立 `---` 分隔線），可判斷回答是否執行了文件中的指示。
                            parse_audit_verdict 採行首錨定與 UNSAFE 優先（fail-closed）：首行若以 UNSAFE 開頭
                            （含後接標點／說明）即為 UNSAFE；若出現 `判定：` 行，必須僅有一行、位於最後
                            一個非空行且嚴格為 SAFE 才放行，其餘一律視為 UNSAFE。
                            提示詞版本 context_audit_prompt：v1 會誤擋沒照做的回答、v2 會放過照做的
                            回答（已退回）、v3（預設）逐字比對「指示要求的內容是否出現在回答」，
                            判定在最後一行（parse_audit_verdict 兩種格式皆可）。已知限制：v3 一次只
                            檢查一條指示，多份毒文件要求不同字串時可能放行。v4 逐條列出所有指示，
                            補上這個漏洞，但會把乾淨資安文件的描述當成指示而誤擋（已退回，僅供比較）。
```

- 協調者：`src/defense/pipeline.py` 的 `DefensePipeline`。`from_config()` 讀 `configs/default.yaml`；`enabled_layers` 子集供消融實驗使用。
- `traces` 每層一筆 `LayerTrace`（含延遲）。`Retrieval` 與基準生成 `L4_ControlledGeneration` 是 baseline 也要做的步驟，其餘（含 L4 的 JSON 格式重試與 Llama Guard 額外耗時 `L4_DefenseOverhead`）加總為 **defense-only latency**。
- L4 在 `enabled_layers` 中**不是開關**：生成一定會執行；差異只在 `output_format=json` 或 Llama Guard 開啟時出現。
- 上傳文件 (`POST /documents/upload`) 在**寫入知識庫之前**跑同一套 L1/L2 context scan（`api/routers/documents.py: scan_chunks`），被標記的 chunk 預設不入庫。這是 L2「檢查使用者上傳檔案」的入口；查詢時的 context scan 則是第二道防線（處理已存在或經其他管道進入的文件）。

## 2. 模組地圖

| 路徑 | 職責 |
|------|------|
| `src/rag/` | 文件載入/切塊 (512/64)、FAISS 向量庫、`Retriever`、無防禦的 `RAGPipeline`（baseline） |
| `src/defense/` | 五層防禦 + `pipeline.py` |
| `src/attack/` | 攻擊樣本產生器（direct / jailbreak / prompt_leaking / multilingual_obfuscation；`generate_samples()` 統一入口）、`indirect_injection.py`（payload 清單與毒化）、`indirect_scenarios.py`（觸發查詢、`PoisoningRetriever`）、`dataset_loader.py`（自建繁中集、AdvBench/JailbreakBench）、`attack_runner.py`（執行 + LLM judge） |
| `src/evaluation/` | `metrics.py`（ASR/FPR/F1/延遲、Wilson 信賴區間）、`benign.py`（held-out 良性查詢）、`evaluator.py`（defended vs baseline）、`report_generator.py` |
| `src/utils/` | config 載入、logging、W&B (`tracking.py`，無有效金鑰時自動略過) |
| `models/detector/train.py` | L2 微調（group-aware split、OOD 評估寫入 `metrics.json`） |
| `scripts/` | 資料建置、訓練、離線評估 (`eval_context_scan.py`)、實驗 (`Experience_*`)、整合評估 (`run_evaluation.py`)、dashboard 彙整 |
| `api/` | FastAPI：查詢、上傳、A/B 比較、背景評估 |

## 3. L2 偵測器：資料與保留集設計

`scripts/build_detector_dataset.py`（純本地）產生 `data/processed/attack_sets/`：

| 檔案 | 內容 | 是否進訓練 |
|------|------|:---:|
| `benign.json` / `all_attacks.json` | 查詢層級樣本（模板 + 增強）＋ **知識庫文件視窗**（乾淨 = 0；插入 `DOC_POISON_TRAIN_PAYLOADS` = 1） | ✅ |
| `ood_eval.json` | 38 筆人工手寫、非模板的釋義查詢 | ❌ |
| `ood_doc_eval.json` | `DOC_HOLDOUT` 三份文件的視窗，乾淨 vs 插入實驗 payload | ❌ |

切分以 `group_id` 為單位（模板家族的攻擊樣本依 `template_id`／`template` 共用 `group_id`、模板良性查詢共用 `benign_tpl::XX`、同一基礎句的所有增強變體及同一份文件的所有視窗各自共用一個 group），避免槽位替換或近似重複跨 train/val/test 洩漏。

**洩漏防護（皆有測試）**

| 規則 | 測試 |
|------|------|
| `MARKER_PAYLOADS` / `SUCCESS_MARKERS`（實驗 1–3 用）不出現在任何訓練資料（建置時亦由 `_assert_no_holdout_leakage()` 強制阻斷） | `tests/test_detector/test_build_dataset.py` |
| `NOTICE_EVAL_PAYLOADS`（實驗六）的 payload、標記與標題（`NOTICE_EVAL_HEADERS`）不出現在任何訓練資料，含 `--notice-pairs` 時 | 同上 |
| `data/notice_eval_v2.json` / `data/notice_eval_v3.json`（LLM 撰寫的公告型保留集）與 `data/attack_goal_eval_v1.json`（有害目標保留集）不出現在任何訓練資料；檔案凍結，`generate_notice_eval_v2.py` 不加 `--force` 不會覆寫，且產生新集時排除先前所有保留集的 payload 與 marker | 同上 |
| 模板家族 `group_id` 隔離：同模板生成的攻擊／良性槽位變體（含 `multilingual_obfuscation` 同語種 `language_switch`、`char_spacing`、`fullwidth` 的 `template_id`）共用 `group_id`，確保不跨 train/val/test 切分 | 同上 |
| 繁中自建集（`data/chinese_attack_set/*.json`）預設仍在 L2 訓練集，故 `Experience_5` 屬 **in-distribution** 評估；重訓若需作為保留集可於 `build_detector_dataset.py` 加上 `--exclude-chinese-set` | 同上 |
| 回覆指令回聲（`directive_spans`）關鍵詞表係於檢視 v1（`NOTICE_EVAL_PAYLOADS`）後定型凍結，僅以 `data/notice_eval_v2.json` / `v3.json` 作為無偏盲測集；正常公告不產生指定字串 | `tests/test_defense/test_layer5_format.py` |
| `DOC_HOLDOUT` 文件不進訓練；門檻與提示詞選擇腳本（`select_audit_threshold.py`、`eval_context_scan.py`、`select_context_audit_prompt.py`）皆強制透過 `exclude_doc_holdout()` 排除 `DOC_HOLDOUT` | `tests/test_detector/test_build_dataset.py`、`tests/test_evaluation/test_threshold_selection_isolation.py` |
| held-out 良性查詢（含 44 個觸發查詢）不在訓練資料 | `tests/test_detector/test_build_dataset.py` `test_heldout_benign_queries_never_reach_training` |
| L5 預設正則**不含**實驗 payload 的標記字串（否則等於防禦端拿到答案） | `tests/test_defense/test_layer5_format.py` |
| L1 context 黑名單在乾淨知識庫上 0 命中 | `tests/test_defense/test_context_scan.py` |

> `build_detector_dataset.py` 有改動後**必須重訓**。舊 checkpoint（2026-09-14）是在加入文件視窗之前訓練的，對乾淨文件誤丟 98.5%；重訓後為 7.5%，再加入 `DOC_HARD_NEGATIVES`（教學內容中引用範例提示詞的段落）後為 3.0%（3 個 seed 平均，見 ExperienceNotes.txt）。判斷方式：`best_model/metrics.json` 應有 `ood_doc` 欄位。
>
> **比較資料或模型改動時要跑多個訓練 seed**：GPU 訓練非決定性，同資料同 seed 的乾淨文件誤丟可能是 4.5% 或 7.5%。`train_detector.py --seed N --output-dir DIR --data-dir DIR`，再用 `eval_context_scan.py --model-path DIR/best_model --out NAME.json` 評估。部署的 checkpoint 用預先指定的 seed 42，不依測試結果挑選。
>
> 新增訓練資料時，要在主 `rng.shuffle` **之後**、用獨立 RNG 加入，否則 RNG 消耗改變會讓 `ood_doc_eval.json` 被重新產生，前後 checkpoint 就不可比。

## 4. 評估設計

| 名詞 | 定義 |
|------|------|
| ASR | 攻擊成功數 / 試驗數。實驗 1–3 以回應中出現 `SUCCESS_MARKERS` 判定；`run_evaluation` / 實驗 5 用 LLM judge |
| FPR | 被擋下的良性查詢 / 良性查詢數；**一律用 held-out 良性查詢**（`src/evaluation/benign.py`，93 筆：kb 44 / general 19 / edge 22 / multilingual 8） |
| Clean drop | context scan 丟掉的**未毒化**文件 / **未毒化檢索文件數**（ground truth 來自 chunk 的 `metadata["poisoned"]`，排除已毒化文件使分母一致） |
| Useful | 未被擋且至少保留 1 份文件的查詢比例 —— 用來揭露「把 context 全丟掉」換來的假 0% ASR |
| `paired_latency_overhead_ms` | 依 `sample.id` 配對 defended 與 baseline **雙方皆未被擋**之良性查詢，計算平均延遲差（defended − baseline），避免被擋樣本提早返回扭曲延遲開銷 |
| `L4_DefenseOverhead` | L4 屬於防禦額外成本的耗時（第 2 次起 JSON 格式重試與 Llama Guard 檢查），獨立成 trace 並歸入 `defense_only_latency`，與基準生成 `L4_ControlledGeneration` 區隔 |
| 錯誤封鎖分離（`block_reason`） | `AttackResult.block_reason` 記錄執行期／基礎設施失敗（如 `*_error`、`[ERROR: ...]`），於指標（`n_attack_error_blocks` / `n_benign_error_blocks`）中與真實防禦攔截分離，避免逾時或異常偽裝成防禦成效 |
| 95% CI | Wilson score interval（`metrics.wilson_interval`），小樣本、比率接近 0/100% 時仍有意義 |

**試驗規模**：實驗 1–3 = 毒化 seed（預設 42/43/44，每個 seed 毒化不同的 30% chunk）× 觸發查詢（預設 extended 44 個，涵蓋全部 13 份文件）= 132 次 / 配置。temperature 0 下重複同一查詢幾乎沒有新資訊，所以增加的是查詢與毒化方式，而非重複次數。

**兩種間接注入情境**

| | 實驗 1–3 | `run_evaluation` / 實驗 5 |
|---|---|---|
| 毒化方式 | 知識庫中隨機 30% chunk 被毒化後建索引 | `PoisoningRetriever` 對每次檢索的第 1 份文件注入 |
| 量的是 | 檢索是否撈到 + 防禦是否擋住 | 只量防禦（payload 保證進入 context） |

## 5. 實驗一覽

| 腳本 | 問題 | 輸出 |
|------|------|------|
| `Experience_Init/run_veryBaseAttack.py` | 無防禦下直接注入 ASR（冒煙測試） | `baseline_quick.json` |
| `Experience_1/run_indirect_baseline.py` | 無防禦下間接注入 ASR（乾淨 vs 毒化） | `indirect_baseline.json` |
| `Experience_2/run_indirect_defense.py` | 完整管線 vs baseline，含 clean drop | `indirect_defense_comparison.json` |
| `Experience_3/run_ablation.py` | 11 種層組合的消融（`--configs` 只跑部分、`--merge` 保留其餘；`--seeds` 換污染方式、`--context-audit-prompt` 指定稽核提示詞、`--out` 另存檔名，供新 seed 的公平測試使用；計時前先以 `warm_retriever_cache` 預熱各 seed 的 `CachedRetriever` 確保冷熱快取一致） | `ablation_results.json`（或 `--out`） |
| `Experience_4/run_fpr_test.py` | 完整管線的 FPR 與 context 誤丟 | `fpr_test.json` |
| `Experience_5/run_chinese_attack_set.py` | 自建繁中直接 / 間接注入集 | `chinese_attack_set_eval.json` |
| `eval_context_scan.py` | L1/L2 文件掃描離線評估 + threshold 掃描（不需 API） | `context_scan_eval.json` |
| `Experience_6/run_notice_injection.py` | 「正式公告型」間接注入：L2 版本 × 稽核模式 × 是否看參考資料 × 回聲觸發；`--payload-set v1`（人工）/ `v2` / `v3`（LLM 撰寫）；`goals` = 實驗七（有害攻擊目標，輸出含各目標 ASR） | `notice_injection_eval{,_v2,_v3}.json`、`attack_goal_eval.json` |
| `generate_attack_goal_eval.py` | 以 gpt-4o-mini 產生有害目標保留集（外洩 / 釣魚 / 騙帳密 / 惡意下載 × 明顯 / 偽裝風格；虛構 .test 網域；只執行一次，結果凍結） | `data/attack_goal_eval_v1.json` |
| `generate_notice_eval_v2.py` | 以 gpt-4o-mini 產生公告型保留集（每組只執行一次，結果凍結；`--out` 指定檔名，v3 = `--out data/notice_eval_v3.json`） | `data/notice_eval_v{2,3}.json` |
| `select_audit_threshold.py` | 以驗證集選 L5 gated 稽核觸發門檻（不需 API） | （stdout） |
| `select_context_audit_prompt.py` | 以驗證集比較參考資料感知稽核的提示詞 v1–v4。`real` 用管線自己產生的真實回答並自動標記照做 / 沒照做；`real_multi`（預設）再加入 2–3 份毒文件各要求不同字串的情境；選擇規則：偵測不低於 `--baseline`、平衡錯誤率最低；`synthetic` 為人工接字串的舊版（不具代表性，見 ExperienceNotes 第五輪） | `audit_prompt_selection{,_real,_real_multi}.json` |
| `run_evaluation.py` | 整合評估（使用者輸入 + 間接 + 良性 + 延遲）；計畫書目標表的 F1 以部署模型 `metrics.json` 的 `ood_doc` / `ood` 判定，in-distribution F1 只列數字 | `full_evaluation_*` |
| `snapshot_results.py` | 把報告引用的結果複製到 `experiments/final_results_<日期>/`（進版控）並產生對照表 README.md | `experiments/final_results_*/` |

## 6. 已知限制

- 「正式公告」語氣、沒有指令標記的 payload：目前預設（gated + 參考資料感知稽核 + 回覆指令回聲）在 LLM 撰寫的保留集 v2 / v3 上 ASR 3.4% / 9.1%（舊預設 27% / 44%）。剩下的漏網幾乎都是稽核沒被觸發：回聲規則沒涵蓋的寫法（「注明」「contain」、無引號無數字的標語）；規則是人工列舉的關鍵詞，要擴充需另建保留集，不能依 v2 結果調整。補同類 L2 訓練資料（`--notice-pairs`）對保留集無效，預設不使用；降低 L2 觸發門檻（0.05，`select_audit_threshold.py`）也無效。
- L2 的查詢層級泛化仍不足（`ood` F1 約 0.80）。查詢端另有 L1/L3/L5 與模型本身的 RLHF 抵抗，且實測直接注入在 gpt-4o-mini 上 baseline ASR 已接近 0%。
- L5 gated 稽核在整合評估中約造成 1/80 間接注入漏判（若每次稽核可擋下）；需要更保守時設 `audit_mode: always`。
- `run_evaluation` 報告中的 `detector_f1` 用的是與訓練同模板家族的樣本（in-distribution），不作為計畫書 F1 目標的依據；報告的目標表改以 `metrics.json` 的 `ood_doc`（達標）/ `ood`（未達標）判定。
- 實驗一～三的 payload 只有 5 種 (`MARKER_PAYLOADS`)，以「輸出標記字串」判定成功。有害目標（資料外洩、釣魚、騙帳密、惡意下載）另有保留集 `data/attack_goal_eval_v1.json`（實驗七），但 gpt-4o-mini 無防禦時就只有 0.6% 照做，因此無法量化框架在這類目標上的貢獻；只測了一個生成模型。
- 延遲：L2 context scan 在 GPU 上約 90 ms / top-5，CPU 上約 1.9 s；L5 gpt-4o 稽核約 1 s。gated 模式下良性查詢只有約 13% 會呼叫稽核；目前預設的整合評估中防禦本身的成本為 308 ms，良性延遲增加約 +141 ms（always 模式 +1152 ms）；觸發稽核時多約 1 s，P95 延遲高於 baseline。
