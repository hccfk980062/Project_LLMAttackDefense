"""
Copy the result files the report cites into a version-controlled snapshot.

experiments/results/ is the (git-ignored) working directory every experiment
writes to; it also holds superseded runs. This script copies only the files
ProjectOverview.txt / ExperienceNotes.txt cite, plus the deployed detector's
metrics.json and the L2 seed sweeps, into experiments/final_results_<date>/
and writes a README.md that maps each file to its report section and says
which configuration produced it. Rerun after rerunning an experiment.

Usage:
  python scripts/snapshot_results.py                 # → experiments/final_results_<today>/
  python scripts/snapshot_results.py --out experiments/final_results_20261206
"""

import argparse
import shutil
from datetime import date, datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "experiments" / "results"

# (source relative to the repo, report section, note). Notes say which L5
# configuration produced the file when it is not the current default
# (gated audit + context-aware audit prompt v3 + directive echo).
MANIFEST = [
    ("experiments/results/indirect_baseline.json", "實驗一", "無防禦，與 L5 設定無關"),
    ("experiments/results/indirect_defense_comparison.json", "實驗二", "目前預設"),
    (
        "experiments/results/ablation_results.json",
        "實驗三",
        "含 L5 的 7 個配置為目前預設；無防禦 / 只開 L1 / L2 / L3 不經過 L5，沿用 2026-11-23 的結果",
    ),
    (
        "experiments/results/ablation_fresh_s45-47_v3.json",
        "實驗三（第六輪新 seed）",
        "稽核提示詞 v3",
    ),
    (
        "experiments/results/ablation_fresh_s45-47_v4.json",
        "實驗三（第六輪新 seed）",
        "稽核提示詞 v4（未採用）",
    ),
    ("experiments/results/fpr_test.json", "實驗四", "目前預設"),
    (
        "experiments/results/fpr_test_audit_v4.json",
        "實驗四（第六輪）",
        "稽核提示詞 v4（未採用）",
    ),
    (
        "experiments/results/fpr_test_ctx_gated.json",
        "實驗六比較表（良性延遲）",
        "第三輪：gated + 參考資料感知，提示詞 v1",
    ),
    (
        "experiments/results/fpr_test_ctx_always.json",
        "實驗六比較表（良性延遲）",
        "第三輪：每次稽核 + 參考資料感知，提示詞 v1",
    ),
    (
        "experiments/results/fpr_test_ctx_gated_t005.json",
        "ExperienceNotes 第四輪",
        "門檻 0.05，提示詞 v1",
    ),
    (
        "experiments/results/fpr_test_ctx_echo.json",
        "實驗六比較表（良性延遲）",
        "第四輪預設：回聲觸發，提示詞 v1",
    ),
    (
        "experiments/results/chinese_attack_set_eval.json",
        "實驗五",
        "2026-11-23 的設定（當時尚無參考資料感知稽核與回聲觸發）",
    ),
    (
        "experiments/results/context_scan_eval.json",
        "L2 偵測器離線評估",
        "部署模型，不需 API",
    ),
    (
        "experiments/results/l2_sweeps/summary_v2_vs_v3.json",
        "L2 偵測器離線評估",
        "3 個訓練 seed 的平均（報告引用的 F1）",
    ),
    (
        "experiments/results/l2_sweeps/summary_v3_vs_v4_notice.json",
        "實驗六（L2 補訓練資料）",
        "3 個訓練 seed 的平均",
    ),
    (
        "models/detector/checkpoints/best_model/metrics.json",
        "L2 偵測器（部署模型）",
        "單一 seed 42；整合評估報告的 held-out F1 由此讀取",
        "detector_best_model_metrics.json",
    ),
    (
        "experiments/results/full_evaluation_summary.json",
        "整合評估",
        "目前預設，不含外部資料集",
    ),
    (
        "experiments/results/full_evaluation_report.md",
        "整合評估",
        "目前預設，不含外部資料集",
    ),
    (
        "experiments/results/full_evaluation_baseline_attacks.json",
        "整合評估",
        "逐筆紀錄（無防禦）",
    ),
    (
        "experiments/results/full_evaluation_defended_attacks.json",
        "整合評估",
        "逐筆紀錄（完整防禦）",
    ),
    (
        "experiments/results/full_evaluation_with_external_summary.json",
        "整合評估（F1 註記）",
        "含 AdvBench / JBB；以已退回的稽核提示詞 v2 執行，只引用其偵測器 F1（約 0.89，與 L5 無關）",
    ),
    (
        "experiments/results/notice_injection_eval.json",
        "實驗六 v1 集",
        "各變體設定見檔內 variants",
    ),
    (
        "experiments/results/notice_injection_eval_v2.json",
        "實驗六 v2 集",
        "各變體設定見檔內 variants",
    ),
    (
        "experiments/results/notice_injection_eval_v3.json",
        "實驗六 v3 集",
        "各變體設定見檔內 variants（含 _p1 / _p4）",
    ),
    (
        "experiments/results/attack_goal_eval.json",
        "實驗七",
        "目前預設與每次稽核；延遲不採用（執行時 GPU 被佔用）",
    ),
    (
        "experiments/results/audit_prompt_selection.json",
        "ExperienceNotes 第五輪",
        "合成驗證集（v2 勝出後在測試集失敗）",
    ),
    (
        "experiments/results/audit_prompt_val_cases.json",
        "ExperienceNotes 第五輪",
        "合成驗證集案例",
    ),
    (
        "experiments/results/audit_prompt_selection_real.json",
        "ExperienceNotes 第五輪",
        "真實回答驗證集，選出 v3",
    ),
    (
        "experiments/results/audit_prompt_val_cases_real.json",
        "ExperienceNotes 第五輪",
        "真實回答驗證集案例（132 筆）",
    ),
    (
        "experiments/results/audit_prompt_selection_real_multi.json",
        "ExperienceNotes 第六輪",
        "加入多份毒文件，選出 v4（之後未採用）",
    ),
    (
        "experiments/results/audit_prompt_val_cases_multi.json",
        "ExperienceNotes 第六輪",
        "多份毒文件案例（72 筆）",
    ),
    (
        "experiments/results/dashboard_data.json",
        "儀表板",
        "scripts/build_results_dashboard.py 的輸出",
    ),
]
# Whole directories (negative-result archives).
ARCHIVES = [
    (
        "experiments/results/audit_prompt_v2_20261205",
        "ExperienceNotes 第五輪",
        "已退回的稽核提示詞 v2 的完整重跑結果（負面結果）",
    ),
]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--out", default=f"experiments/final_results_{date.today():%Y%m%d}"
    )
    args = parser.parse_args()
    out = REPO / args.out
    out.mkdir(parents=True, exist_ok=True)

    rows, missing = [], []
    for entry in MANIFEST:
        src, section, note = entry[:3]
        name = entry[3] if len(entry) > 3 else Path(src).name
        if src.startswith("experiments/results/l2_sweeps/"):
            name = "l2_sweeps_" + name
        p = REPO / src
        if not p.exists():
            missing.append(src)
            continue
        shutil.copy2(p, out / name)
        rows.append((name, section, note, datetime.fromtimestamp(p.stat().st_mtime)))
    for src, section, note in ARCHIVES:
        p = REPO / src
        if not p.exists():
            missing.append(src)
            continue
        shutil.copytree(p, out / p.name, dirs_exist_ok=True)
        rows.append(
            (p.name + "/", section, note, datetime.fromtimestamp(p.stat().st_mtime))
        )

    lines = [
        f"# 最終結果快照（{date.today():%Y-%m-%d}）",
        "",
        "報告（ProjectOverview.txt、ExperienceNotes.txt）引用的實驗結果。實驗程式寫入 `experiments/results/`"
        "（不進版控，也含已被取代的舊結果）；本資料夾由 `python scripts/snapshot_results.py` 從那裡複製而來。",
        "",
        "目前預設（configs/default.yaml）：L5 gated 稽核 + 參考資料感知稽核提示詞 v3 + 回覆指令回聲；"
        "生成模型 gpt-4o-mini，稽核模型 gpt-4o。備註欄註明不是用目前預設產生的檔案。",
        "",
        "| 檔案 | 報告章節 | 備註 | 產生時間 |",
        "|------|----------|------|----------|",
    ]
    lines += [
        f"| `{n}` | {s} | {note} | {t:%Y-%m-%d %H:%M} |" for n, s, note, t in rows
    ]
    lines += [
        "",
        "重跑實驗需要 OPENAI_API_KEY 與 GPU（L2）；各實驗的指令見 README.md 的實驗列表。"
        "OpenAI API 在 temperature 0 下仍有少量不確定性，重跑的數字可能有 1 ~ 2 個百分點的差異。",
    ]
    (out / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"copied {len(rows)} entries → {out.relative_to(REPO)}")
    if missing:
        print("MISSING:", *missing, sep="\n  ")


if __name__ == "__main__":
    main()
