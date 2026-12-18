#!/usr/bin/env bash
# 2026-12-18 使用者同意:E2-gaincap 跑完後補 E3 的 TMMLU+ + 裁罰決策任務。
# base/E1/E2 逐模型快取已存在 → 只會實際跑 E3;結果併入 docs/results/forgetting_decision.json
# (原三模型版備份:forgetting_decision_baseE1E2_20261218.json)
set -u
cd /home/renhe/gemma4_pretrain
LOG=logs/dss_revision.log
until grep -q "### done ###" "$LOG"; do sleep 300; done
echo "[$(date '+%F %T')] ### [3] TMMLU+ + penalty: E3 ###" | tee -a "$LOG"
conda run --no-capture-output -n gemma3_env python3 -u scripts/eval_forgetting_decision.py >> logs/forgetting_decision_E3.log 2>&1 \
  || echo "[$(date '+%F %T')] [warn] E3 eval exit $?" | tee -a "$LOG"
echo "[$(date '+%F %T')] ### [3] done ###" | tee -a "$LOG"
