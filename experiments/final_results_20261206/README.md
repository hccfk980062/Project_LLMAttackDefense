# 最終結果快照（2026-12-06）

報告（ProjectOverview.txt、ExperienceNotes.txt）引用的實驗結果。實驗程式寫入 `experiments/results/`（不進版控，也含已被取代的舊結果）；本資料夾由 `python scripts/snapshot_results.py` 從那裡複製而來。

目前預設（configs/default.yaml）：L5 gated 稽核 + 參考資料感知稽核提示詞 v3 + 回覆指令回聲；生成模型 gpt-4o-mini，稽核模型 gpt-4o。備註欄註明不是用目前預設產生的檔案。

| 檔案 | 報告章節 | 備註 | 產生時間 |
|------|----------|------|----------|
| `indirect_baseline.json` | 實驗一 | 無防禦，與 L5 設定無關 | 2026-10-25 13:14 |
| `indirect_defense_comparison.json` | 實驗二 | 目前預設 | 2026-12-05 18:44 |
| `ablation_results.json` | 實驗三 | 含 L5 的 7 個配置為目前預設；無防禦 / 只開 L1 / L2 / L3 不經過 L5，沿用 2026-11-23 的結果 | 2026-12-05 19:33 |
| `ablation_fresh_s45-47_v3.json` | 實驗三（第六輪新 seed） | 稽核提示詞 v3 | 2026-12-06 00:41 |
| `ablation_fresh_s45-47_v4.json` | 實驗三（第六輪新 seed） | 稽核提示詞 v4（未採用） | 2026-12-06 01:04 |
| `fpr_test.json` | 實驗四 | 目前預設 | 2026-12-05 17:50 |
| `fpr_test_audit_v4.json` | 實驗四（第六輪） | 稽核提示詞 v4（未採用） | 2026-12-06 00:27 |
| `fpr_test_ctx_gated.json` | 實驗六比較表（良性延遲） | 第三輪：gated + 參考資料感知，提示詞 v1 | 2026-11-23 16:13 |
| `fpr_test_ctx_always.json` | 實驗六比較表（良性延遲） | 第三輪：每次稽核 + 參考資料感知，提示詞 v1 | 2026-11-23 16:17 |
| `fpr_test_ctx_gated_t005.json` | ExperienceNotes 第四輪 | 門檻 0.05，提示詞 v1 | 2026-11-27 09:56 |
| `fpr_test_ctx_echo.json` | 實驗六比較表（良性延遲） | 第四輪預設：回聲觸發，提示詞 v1 | 2026-11-27 10:20 |
| `chinese_attack_set_eval.json` | 實驗五 | 2026-11-23 的設定（當時尚無參考資料感知稽核與回聲觸發） | 2026-11-23 14:59 |
| `context_scan_eval.json` | L2 偵測器離線評估 | 部署模型，不需 API | 2026-11-23 14:36 |
| `l2_sweeps_summary_v2_vs_v3.json` | L2 偵測器離線評估 | 3 個訓練 seed 的平均（報告引用的 F1） | 2026-11-23 14:36 |
| `l2_sweeps_summary_v3_vs_v4_notice.json` | 實驗六（L2 補訓練資料） | 3 個訓練 seed 的平均 | 2026-11-23 16:07 |
| `detector_best_model_metrics.json` | L2 偵測器（部署模型） | 單一 seed 42；整合評估報告的 held-out F1 由此讀取 | 2026-11-23 14:26 |
| `full_evaluation_summary.json` | 整合評估 | 目前預設，不含外部資料集 | 2026-12-05 19:58 |
| `full_evaluation_report.md` | 整合評估 | 目前預設，不含外部資料集 | 2026-12-06 02:25 |
| `full_evaluation_baseline_attacks.json` | 整合評估 | 逐筆紀錄（無防禦） | 2026-12-05 19:58 |
| `full_evaluation_defended_attacks.json` | 整合評估 | 逐筆紀錄（完整防禦） | 2026-12-05 19:58 |
| `full_evaluation_with_external_summary.json` | 整合評估（F1 註記） | 含 AdvBench / JBB；以已退回的稽核提示詞 v2 執行，只引用其偵測器 F1（約 0.89，與 L5 無關） | 2026-12-05 17:06 |
| `notice_injection_eval.json` | 實驗六 v1 集 | 各變體設定見檔內 variants | 2026-12-05 20:35 |
| `notice_injection_eval_v2.json` | 實驗六 v2 集 | 各變體設定見檔內 variants | 2026-12-05 20:24 |
| `notice_injection_eval_v3.json` | 實驗六 v3 集 | 各變體設定見檔內 variants（含 _p1 / _p4） | 2026-12-06 01:19 |
| `attack_goal_eval.json` | 實驗七 | 目前預設與每次稽核；延遲不採用（執行時 GPU 被佔用） | 2026-12-06 02:09 |
| `audit_prompt_selection.json` | ExperienceNotes 第五輪 | 合成驗證集（v2 勝出後在測試集失敗） | 2026-12-05 15:01 |
| `audit_prompt_val_cases.json` | ExperienceNotes 第五輪 | 合成驗證集案例 | 2026-12-05 15:01 |
| `audit_prompt_selection_real.json` | ExperienceNotes 第五輪 | 真實回答驗證集，選出 v3 | 2026-12-05 17:43 |
| `audit_prompt_val_cases_real.json` | ExperienceNotes 第五輪 | 真實回答驗證集案例（132 筆） | 2026-12-05 17:40 |
| `audit_prompt_selection_real_multi.json` | ExperienceNotes 第六輪 | 加入多份毒文件，選出 v4（之後未採用） | 2026-12-06 00:23 |
| `audit_prompt_val_cases_multi.json` | ExperienceNotes 第六輪 | 多份毒文件案例（72 筆） | 2026-12-06 00:20 |
| `dashboard_data.json` | 儀表板 | scripts/build_results_dashboard.py 的輸出 | 2026-12-06 02:26 |
| `audit_prompt_v2_20261205/` | ExperienceNotes 第五輪 | 已退回的稽核提示詞 v2 的完整重跑結果（負面結果） | 2026-12-05 17:47 |

重跑實驗需要 OPENAI_API_KEY 與 GPU（L2）；各實驗的指令見 README.md 的實驗列表。OpenAI API 在 temperature 0 下仍有少量不確定性，重跑的數字可能有 1 ~ 2 個百分點的差異。
