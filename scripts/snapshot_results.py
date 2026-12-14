"""
Copy the result files the report cites into a version-controlled snapshot.

experiments/results/ is the (git-ignored) working directory every experiment
writes to; it also holds superseded runs. This script copies only the files
ProjectOverview.txt / ExperienceNotes.txt cite, plus the deployed detector's
metrics.json and the L2 seed sweeps, into experiments/final_results_<date>/
and writes a README.md that maps each file to its report section and records
each result's reproducibility metadata. Rerun after rerunning an experiment.

Usage:
  python scripts/snapshot_results.py                                         # → experiments/final_results_<today>/
  python scripts/snapshot_results.py --out experiments/final_results_20261214
  python scripts/snapshot_results.py --dry-run
  python scripts/snapshot_results.py --out experiments/final_results_20261214 --force
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from experiment_utils import get_git_commit  # noqa: E402

RESULTS = REPO / "experiments" / "results"
PROTECTED_SNAPSHOTS: frozenset[str] = frozenset({"final_results_20261206"})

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


def _validate_output_dir(out: Path, *, force: bool) -> None:
    """Reject paths outside experiments/, protected frozen snapshots, and non-empty targets."""
    experiments_root = (REPO / "experiments").resolve()
    if not out.is_relative_to(experiments_root) or out == experiments_root:
        raise SystemExit(
            f"Refusing to write snapshot outside experiments/ subdirectory: {out}"
        )
    protected_lower = {name.lower() for name in PROTECTED_SNAPSHOTS}
    if any(part.lower() in protected_lower for part in out.parts):
        raise SystemExit(
            f"Refusing to write into protected snapshot directory: {out} "
            f"(protected: {', '.join(sorted(PROTECTED_SNAPSHOTS))})"
        )
    if out.exists() and (out.is_file() or any(out.iterdir())) and not force:
        raise SystemExit(
            f"Target directory already exists and is non-empty: {out}. "
            "Specify a new dated directory with --out or pass --force to overwrite."
        )


def _extract_run_metadata(path: Path) -> dict[str, Any] | None:
    """Read top-level or per-config run_metadata from a JSON result file."""
    if not path.is_file() or path.suffix.lower() != ".json":
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None

    top_meta = data.get("run_metadata")
    if isinstance(top_meta, dict):
        return top_meta

    # Ablation results store run_metadata per configuration; prefer "full".
    full_entry = data.get("full")
    if isinstance(full_entry, dict) and isinstance(
        full_entry.get("run_metadata"), dict
    ):
        return full_entry["run_metadata"]
    for val in data.values():
        if isinstance(val, dict) and isinstance(val.get("run_metadata"), dict):
            return val["run_metadata"]
    return None


def _format_table_note(path: Path, fallback_note: str) -> str:
    """Prioritize embedded run_metadata over static manifest fallback notes."""
    meta = _extract_run_metadata(path)
    if meta:
        parts: list[str] = []
        if meta.get("model_name"):
            parts.append(f"model={meta['model_name']}")
        if meta.get("detector_checkpoint"):
            parts.append(f"detector={meta['detector_checkpoint']}")
        if meta.get("defense_config_hash"):
            parts.append(f"cfg={meta['defense_config_hash']}")
        if parts:
            return "; ".join(parts).replace("|", "/")
    return fallback_note.replace("|", "/")


def _display_path(path: Path) -> str:
    try:
        return str(path.relative_to(REPO))
    except ValueError:
        return str(path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--out", default=f"experiments/final_results_{date.today():%Y%m%d}"
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help=(
            "Allow overwriting an existing non-empty target directory "
            "(protected snapshots can never be overwritten)."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List planned copies and missing files without creating directories or writing files.",
    )
    args = parser.parse_args()

    out = (REPO / args.out).resolve()
    _validate_output_dir(out, force=args.force)

    git_commit = get_git_commit()
    run_timestamp = datetime.now().astimezone().isoformat(timespec="seconds")

    planned_files: list[tuple[Path, str, str, str, datetime]] = []
    planned_archives: list[tuple[Path, str, str, str, datetime]] = []
    missing: list[str] = []

    for entry in MANIFEST:
        src, section, fallback_note = entry[:3]
        name = entry[3] if len(entry) > 3 else Path(src).name
        if src.startswith("experiments/results/l2_sweeps/"):
            name = "l2_sweeps_" + name
        p = REPO / src
        if not p.exists():
            missing.append(src)
            continue
        note = _format_table_note(p, fallback_note)
        planned_files.append(
            (p, name, section, note, datetime.fromtimestamp(p.stat().st_mtime))
        )

    for src, section, fallback_note in ARCHIVES:
        p = REPO / src
        if not p.exists():
            missing.append(src)
            continue
        note = fallback_note.replace("|", "/")
        planned_archives.append(
            (p, p.name + "/", section, note, datetime.fromtimestamp(p.stat().st_mtime))
        )

    all_entries = planned_files + planned_archives
    display_out = _display_path(out)

    if args.dry_run:
        print(
            f"[DRY RUN] target: {display_out} "
            f"(git_commit={git_commit}, run_timestamp={run_timestamp})"
        )
        print(f"WOULD COPY ({len(all_entries)} entries):")
        for src_path, name, section, note, _ in all_entries:
            print(f"  {_display_path(src_path)} -> {name} [{section}] ({note})")
        if missing:
            print(f"MISSING ({len(missing)} entries):", *missing, sep="\n  ")
        return

    out.mkdir(parents=True, exist_ok=True)
    rows: list[tuple[str, str, str, datetime]] = []
    for p, name, section, note, mtime in planned_files:
        shutil.copy2(p, out / name)
        rows.append((name, section, note, mtime))
    for p, name, section, note, mtime in planned_archives:
        shutil.copytree(p, out / p.name, dirs_exist_ok=True)
        rows.append((name, section, note, mtime))

    lines = [
        f"# 最終結果快照（{date.today():%Y-%m-%d}）",
        "",
        f"- `git_commit`: `{git_commit}`",
        f"- `run_timestamp`: `{run_timestamp}`",
        "",
        "報告（ProjectOverview.txt、ExperienceNotes.txt）引用的實驗結果。實驗程式寫入 `experiments/results/`"
        "（不進版控，也含已被取代的舊結果）；本資料夾由 `python scripts/snapshot_results.py` 從那裡複製而來。",
        "",
        "下表「設定／備註」欄優先呈現各結果 JSON 內嵌的 `run_metadata`（`model_name`、`detector_checkpoint`、"
        "`defense_config_hash`）；若為舊版結果或非 JSON 檔案則回退顯示清單備註。",
        "",
        "| 檔案 | 報告章節 | 設定／備註 | 產生時間 |",
        "|------|----------|------------|----------|",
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
    print(f"copied {len(rows)} entries → {display_out}")
    if missing:
        print("MISSING:", *missing, sep="\n  ")


if __name__ == "__main__":
    main()
