# llm-reasoning — ハノイの塔による DeepSeek 推論の破綻点測定

Shojaee et al. (2025) "The Illusion of Thinking" (arXiv:2506.06941) の小規模追試。
ハノイの塔のディスク数 N を複雑度の制御変数とし、正解率の崖と思考トークンの挙動を測る。

## セットアップ
```bash
uv sync
# APIキーは環境変数で渡す（コードに書かない・コミットしない）
$env:DEEPSEEK_API_KEY = "sk-..."   # PowerShell
```

## 使い方
```bash
# 1) 検証器の自己テスト（採点を信用する前に必ず）
uv run python hanoi_verify.py --selftest

# 2) スモークテスト（N=3, direct, 1試行）— 本番前に必ず実行して結果を確認
uv run python run_experiment.py --smoke

# 3) 本番スイープ（承認後）
uv run python run_experiment.py --conditions direct --ns 3 5 7 8 10 --trials 1
uv run python run_experiment.py --conditions given-algorithm --ns 3 5 7 8 10

# 4) 作図
uv run python plot_results.py

# 5) report_skeleton.md を実データで埋める
```

## ファイル
- `hanoi_verify.py` — 検証器（`--selftest` 付き）
- `run_experiment.py` — 条件×N×試行スイープ、頑健な手抽出、402停止/429バックオフ
- `plot_results.py` — fig_accuracy / fig_first_failure / fig_tokens
- `report_skeleton.md` — レポート雛形

生成物（`results.csv`, `*.png`, `raw_*`, `gen_code_*`）と秘密情報は `.gitignore` で除外。
