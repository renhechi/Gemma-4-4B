#!/usr/bin/env bash
# DSS 審查補件佇列(2026-12-17,使用者同意):
#   [1] 遺忘檢查 TMMLU+ + 裁罰案決策任務(base/E1/E2)  → docs/results/forgetting_decision.json
#   [2] E2-gaincap:E2 + 新增通道有效增益上限(原始通道 0.99 分位),--stop-at-step 400
#       (不用 --max-steps,以保持與 E2-full 相同的 cosine 排程 → 前 400 步可逐步對照)
# 其餘(E2-fix、多種子、LoRA 基線)依使用者決定列為未來研究。
set -u
cd /home/renhe/gemma4_pretrain
PY="conda run --no-capture-output -n gemma3_env python3 -u"
LOG=logs/dss_revision.log
log(){ echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
# 2026-12-17 17:40 重啟:penalty 標籤修正(v2,罰鍰金額漏抽 55/366、法規名截斷、遮蔽補強);
# 與 FinKD 裁罰評估(tmux finkd_pen2)同時跑,兩者都結束才開始 E2-gaincap。
log "### [1/2] TMMLU+ + penalty v2 (base/E1/E2) ###"
$PY scripts/eval_forgetting_decision.py >> logs/forgetting_decision.log 2>&1 || log "[warn] eval exit $?"
while tmux has-session -t finkd_pen2 2>/dev/null; do sleep 120; done
log "### [2/2] E2-gaincap (q=0.99) → step 400 ###"
for try in 1 2 3; do
  $PY scripts/train_lgdsrfpa.py --mode E2 --experiment E2-gaincap --gain-cap-q 0.99 --stop-at-step 400 >> logs/E2-gaincap.log 2>&1
  grep -q '"event": "run_end"' runs/E2-gaincap/metrics.jsonl 2>/dev/null && break
  log "[warn] E2-gaincap try $try ended without run_end"; sleep 60
done
log "### done ###"
