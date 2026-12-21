# DSR 過程記錄（LGDSRFPA on Gemma-4-E4B）— 供後續 DSR 論文使用之原始資料

**期間：2026-09-26 → 2026-12-03** ｜ 機器：GX10（GB10，128 GB 統一記憶體）｜ 專案：`gemma4_pretrain`

本檔為**設計科學研究（DSR）資料記錄**：逐條記下問題、設計決策、建構–評估循環、失敗與修正、
評估結果與論文產出過程，並附證據檔位置。本期論文（DSS 投稿稿）聚焦演算法過程；
**DSR 論文為後續產出，現階段不撰寫**，本檔僅作為其 data。
組織方式：Peffers et al. (2007) DSRM 六階段 → 依時間的 Build–Evaluate 循環（C1…）→ 決策總表 → 證據索引。
（本檔會被 hourly sync 推上 GitHub：不含個人識別資訊；含身分之論文檔一律在 gitignore 的 `paper/dss/` 等處。）

---

## 0. DSRM 階段對照

| DSRM 階段 | 本專案內容 | 主要證據 |
|---|---|---|
| 1 問題識別與動機 | 地端（on-premise）金融 LLM 需持續吸收繁中金融知識；固定架構 further pretraining 無「學習目標」驅動之結構調整；12B 原版在 GX10 不可行（105 tok/s） | `docs/EXPERIMENT_PROTOCOL_E4B.md` §1；論文 §1 |
| 2 解決方案目標 | 以 LGDSRFPA（學習目標 ε 驅動 Weight-Tuning / Structuring / Network-Tuning / Feedback）在可負擔模型上驗證：(a) 能否維持可接受性；(b) 是否優於純權重調整（E1）；(c) 劑量效應（E4）；(d) 單機可行性（E5） | protocol §3 實驗矩陣；論文 RQ1–RQ4 |
| 3 設計與開發 | `scripts/train_lgdsrfpa.py`、`src/lgdsrfpa4/struct_ffn.py`、D_fin v1→v2→v3 建構器、moving z*、控制頻率、資料切換、提前停止 | §1 循環 C1–C9 |
| 4 展示 | E1/E2/E3 完整訓練（GX10 單機） | `runs/*/ARCHIVE.md` |
| 5 評估 | 最終評估（PPL zh/en、QA350）、成對 bootstrap + McNemar + Holm、E4 劑量、E5 可行性、洩漏稽核、文獻缺口系統檢索 | `docs/results/*` |
| 6 溝通 | 中文 SCI 稿 → 英文盲審稿 → DSS 格式稿（數字引用、投稿包） | `paper/`（gitignored 部分） |

---

## 1. Build–Evaluate 循環（依時間）

### C1 模型替換與基礎建構（2026-09-26 ~ 09-27）
- **問題**：原 12B（Gemma-3-TAIDE）在 GX10 僅 ~105 tok/s，E1–E5 完整重做不可行。
- **決策（使用者）**：改用 Gemma 4 系列「4B」重做 proposal ch.3 + experiment design ch.4 E1–E5。Gemma 4 無純 4B → 選 `google/gemma-4-E4B-it`（-it 對應 TAIDE-Chat）。
- **設計**：模組 = 最後一層（idx 41/42）gated FFN，d=2560，p₀=10240 → N_FFN=78.64M，D*=20·N=1.573B tokens（上限）。前綴凍結 → z* 可用凍結 base MLP 精確計算。
- **建構**：D_fin v1（940k docs，1.958B train tok，年報 77.6%），固定順序使 tokens_seen = dose；純 PyTorch trainer（不用 NeMo）；bias-added gated FFN，add/prune/restore 時重映射 AdamW state。
- **評估/發現**：GPU 卡在 ~650 MHz（3.7 TFLOPs，~250 tok/s）。根因 = USB-C PD 控制器 wedge → 韌體 fallback P-state；需 cold drain。→ **DSR 意義**：硬體環境是可行性評估的一等因素（亦可能解釋 12B 的 105 tok/s）。
- seq_len 1024 vs 4096 基準：僅 +7% → 保留 4096。
- **決策（使用者）**：沿用 12B E1-full 模式 — 自適應 ε（0.015，乾淨時 ×0.95，下限 0.005），L_val plateau 提前停止（Δ<1e-3 連 3 次，每 25 步評估，最少 100 步），D* 為上限。v0（ε=0.02）封存 `runs/E3-full_v0_eps0.02`。
- **決策（使用者）**：所有紀錄推上 GitHub（hourly sync）。

### C2 學習目標參考點：fixed → moving z*（2026-09-29）
- **問題**：以凍結 base 為 z*，violations 卡在 62/64，Network-Tuning 從未觸發。
- **選項**：A moving reference（每次控制回合後 z* 更新為後模組網路，對應 Algo 7 Step 4 Feedback）／其他。
- **決策（使用者）**：選 A。E3-full 自 step-100 ckpt 續跑；101–128 列移入 `metrics_discarded_*`。順帶修正 resume RNG（`.cpu()`）bug 與 ε floor。
- **證據**：git commit 2026-09-29 "Learning goal: moving reference z*…"；`runs/E3-movtest`。

### C3 控制頻率（2026-10-01）
- **問題**：每步 drift ≈0.005 vs ε 0.014，25 步一檢 → 永遠 64/64 違反。
- **設計變更**：control_interval 25→1（每次更新後檢查學習目標）；λ 視窗與 NT pruning 每 nt_interval=25 步。resume 時自動移除過時 metrics 列。
- **證據**：`runs/E3-ctl1test`；protocol §6b。

### C4 Structuring 偏離與高增益迴路（2026-10-01，觀察型決策）
- **發現**：每步控制觸發失控迴路 — Node-Adding 中 β=4/ζ 使新通道高增益 → grad_norm 0.25→2，drift↑，每步加滿 8 通道，p 10119→10410（step 274）。
- **實作 vs proposal Eq.16–19 之偏離**：β 增益、up=const、單側 isolation、除以 ā_κ、無有限修復 WT（記錄於 protocol §6b）。
- **決策（使用者）**：**不修改**，照跑至提前停止，作為觀察結果。→ **DSR 意義**：保留「設計缺陷的自然實驗」，使最後能做失敗機制分析（論文 §4 failure mechanism）。

### C5 提前停止規則維持（2026-10-04）
- ΔL_val 噪音大（0.0036–0.0124）；提議移動平均平滑。
- **決策（使用者）**：維持 12B 規則不變（Δ<1e-3 ×3）。參數全表：`docs/PARAMETERS_E4B.md`。

### C6 暫停與不穩定（2026-10-09）
- E3-full 停於 step 1258（使用者離開 >1 月）；自 step 1244 不穩定（grad_norm 40–103，L_val 2.237→2.339）。resume ckpt = step 1200（另存 pre-instability 備份）。`docs/RESUME_NOTE.md`。

### C7 資料品質：D_fin v2（2026-10-10）
- **問題（使用者）**：只要完整資料 — 不完整資料傷害推理。v1 年報 ~77% 為破碎 PDF 表格。
- **建構**：`scripts/build_dfin_v2.py` — 完整性過濾、559 份重排表格年報、行界切塊、安全正規化（NFC + 全形英數/數字分隔→ASCII，**不用 NFKC**）。0.718B train tok（< D*，0.46 D* 處回繞）。
- **錯誤與修正**：一度從 step 0 重啟 v2 → **使用者更正**：應續跑**原** E3-full。錯誤 run 封存 `runs/E3-full_dfin_v2_from0_aborted`。
- **設計**：trainer data_switch（ckpt 存 dfin_dir/data_offset；目錄改變 → 新資料從頭、L_val/plateau/best/EMA 狀態重置）；自 step-1200 續跑。

### C8 資料品質：D_fin v3（2026-10-13）
- **問題（使用者）**：表格必須完整，但資料集**不是只有表格** — 敘述文字保留。v2 仍有 ~35% 破碎片段夾在敘述中。
- **建構**：`scripts/build_dfin_v3.py` — excise() 切除破碎表段保留敘述；chunk_tables() 表格整塊保留／跨塊時重複表頭。v3：敘述 91.3%、完整表格 5.2%、殘餘 3.5%；0.819B train tok。step 1600 自動切換。
- **DSR 意義**：資料是設計人工物的一部分；E3 有混合資料史（v1→v2→v3），E1/E2 僅 v3 → 論文中列為限制。

### C9 結束 E3、跑 E1/E2（2026-10-22 ~ 11-25）
- 2026-10-22 暫停 E3（step 2519，ckpt 2500）讓位其他實驗。
- **2026-11-03 決策（使用者）**：E3 結束於 step 2500（不收斂 → 先跑其他實驗）。保留所有紀錄/ckpt（唯讀，`runs/E3-full/ARCHIVE.md` 含 resume 指示）；E1/E2 結果若相近再決定是否續跑 E3。
- 2026-11-15 E1 提前停止於 step 1550（0.258 D*），L_val 2.5630，acc 1.0。
- **2026-11-24 決策（使用者）**：E2 結束於 step 1550（對齊 E1 停止點；原訂 1500），plateau 2.64–2.66。自動流程 `scripts/end_E2_at_1550.sh` + `--stop-at-step`。
- **2026-11-24 決策（使用者）**：E5 僅 GX10（不使用 AMD AI-Stack 路線）。
- 失敗機制定位：ε 早早觸底；warmup 期 drift 在 step 71 超過 ε → Structuring 對暖身暫態反應 → β=4/ζ 高增益迴路（以 baseline 驗證 E1/E2 前段一致）。

### C10 最終評估（2026-11-26 ~ 12-02）
- E4 細粒度劑量分析（`scripts/e4_dose_analysis.py`，`docs/results/E4_*`）。
- eval_final：PPL 加 BOS 修正（protocol §2g）、全模型 expert answers、可續跑。
- 最終結果（protocol §2h；`docs/results/final_eval.json`）：

| | E1 | E2 | E3 |
|---|---|---|---|
| step | 1550 | 1550 | 2500 |
| ΔL | 0.0008 | 0.0076 | 0.0058 |
| L_val | 2.5630 | 2.6454 | 2.6539 |
| acc / viol | 1.0 / 0 | 0.078 / 59 | 0.094 / 58 |
| p（Δp⁺/Δp⁻） | 10,240 (0/0) | 19,871 (9,631/0) | 22,608 (12,528/160) |
| rb / gn | 0 / 0.38 | 2,198 / 11.8 | 5,657 / 40 |
| GPU 時數、tok/s、峰值 | 228 h, 494, 34.2 GiB | 303 h, 383, 36.9 GiB | 580 h, 364, 37.7 GiB |

- **決策（使用者）**：不做人工專家評估（expert kit 已產出備用：`docs/results/expert_kit_*`）→ 列為限制。

### 2026-12-18 DSS 修訂評估(遺忘 + 決策任務)
`scripts/eval_forgetting_decision.py` → `docs/results/forgetting_decision.json`、`forgetting_decision_items/`。

| | base | E1 | E2 |
|---|---|---|---|
| TMMLU+(19,680 題) | 0.527 | 0.526(p=0.39) | 0.525(p=0.16) |
| 裁罰級距:只看事實 | 0.322 | 0.243(p=4e-4) | 0.150(p=2e-13) |
| 裁罰級距:參考前案 | 0.516 | 0.525(n.s.) | 0.527(n.s.) |
| 違反法規:只看事實 → 參考前案 | 0.317 → 0.790 | 0.134 → 0.792 | 0.063 → 0.773 |
| 只看事實時無法解析(多為拒答) | 51 | 127 | 203 |
| 只算可解析答案的級距正確率 | 0.375 | 0.372 | 0.337 |

- TMMLU+ 無遺忘;給前案時與 base 無差。
- 只看事實時的退步主要來自拒答增加(「法條、金額已遮蔽,我無法判斷…」),不是判斷能力下降。FPT 改變的是指令遵循/拒答傾向。
- 參照:同任務的前案投票基準(不用模型)級距 0.519。

### 2026-12-18 網頁版主稿查核 + 修訂段落
- 主稿改以網頁版 `1_Manuscript_anonymized_LitReview_v2` 為準(`paper/dss/web_master_LitReview_v2.txt`)。
- Crossref 查核 15 個 DOI:全部一致;[45] PDF 斷行(正確 `2024.acl-long.352`)。
- 汙染檢查:366 件裁罰案事實段 100% 出現在 D_fin 的 penalty 來源(平均 20 字窗覆蓋 0.996;`scripts/check_penalty_overlap.py`)→ 決策任務對 E1/E2 為「已見文件」測試;見過兩次仍無法回憶,支持低有效劑量結論。
- 可貼上修訂段落:`paper/dss/REVISION_INSERTS_20261218.md`(§3.7、§4.6 表 10b、§6、摘要、附錄 D)。

### 2026-12-18 E2-gaincap 啟動
- 06:30 開始;`[gain-cap] q=0.99 cap=1.251 (orig median 0.8164)`。
- 約 501 s/step,GPU 96%,34.2 GiB。
- step 1–34 與 E2-full 逐位元相同(決定性)。第一次違規與加節點出現在 step 71,之後才會分岔。

### 2026-12-21 E2-gaincap 結果 + E3 補評估
- **E2-gaincap(400 步,12-18 06:30 → 12-21 11:48,277,878 s)**:與 E2-full 在 400 步(含 16 次 eval)所有指標**逐位元相同**;`gain_reject = 0`(2,629 次 Node-Adding 嘗試無一超過上限 1.251)。step 400:p 12,865、Δp⁺ 2,625、viol 56、acc 0.125、rb 4、gn 3.28、ε 0.005、λ 0、L_val 2.788、ΔL 0.0135。
- 新通道量測(`scripts/analyze_gaincap.py` → `docs/results/E2_gaincap_analysis.json`):增益代理 ‖down‖·‖gate‖ 中位數 0.11(原通道 0.82);gate 範數中位數 6.23(原 0.99);down 範數 0.019(原 0.82);step 400 時僅 9/2,625 超過上限(訓練中長大)。
- **解讀**:迴路不需要大的輸出增益;若由新通道驅動,是經由陡峭閘門(β = 4/ζ)。下一步應以原式 Eq. 17(gate = 單位 γ,無 β)或 E2-fix(暖身後才啟動 ε)檢驗。增益代理上限的設計未能區分兩假說 → 設計者教訓:先量測再設上限。
- **E3 補評估(12-21 11:48–14:16)**:TMMLU+ 0.525(p_Holm 0.30);只看事實 band 0.292(n.s.)、law 0.243(p 0.003);無法解析 89;可解析 band 0.386;給前案 band 0.514、law 0.801(n.s.)。拒答率排序 E2 203 > E1 127 > E3 89 > base 51,與中文 PPL 排序不一致 → 原「E2<E1<base 對應 PPL」說法刪除。無法解析答案中含拒答用語 78–95%。
- Holm 改為三組比較(E1/E2/E3 vs base)。修訂段落已更新:`paper/dss/REVISION_INSERTS_20261218.md`(12-18 版備份 `_v1_baseE1E2.md`)。

---

## 2. 論文產出過程（溝通階段）

| 日期 | 步驟 | 產出／證據 |
|---|---|---|
| 12-02 | 中文 SCI 稿（md + docx + 圖） | `paper/MANUSCRIPT_JOURNAL.{md,docx}` |
| 12-03 | 英文盲審稿 + 標題頁；md_to_docx 審稿模式（空白 metadata、行號/頁碼）；含身分檔不入 git | `paper/MANUSCRIPT_JOURNAL_EN*`（gitignored） |
| 12-03 | 改投 DSS：重構為 DSS 結構（RQ1–RQ4、DG1–DG5 設計含義、Hevner/Peffers/Gregor & Hevner/Abbasi 框架） | `paper/dss/MANUSCRIPT_DSS.md` |
| 12-03 | 依使用者提供之 SciSpace 流程：PRISMA 式系統檢索（OpenAlex 5 查詢：530→506→126 合格；金融持續預訓練 26 篇中 0 篇學習目標驅動；金融 DSS 376 篇中 0 篇涉及持續預訓練/結構變更） | `scripts/lit_screen.py`；`paper/dss/lit/PRISMA.md`、`screen.json`、`manual_coding_C1.json` |
| 12-03 | 引用逐筆核對（OpenAlex 比對年份/作者/標題） | `scripts/verify_refs.py` → `paper/dss/lit/ref_check.md` |
| 12-03 | REFORMS 方法稽核 → 新增資料洩漏檢查：QA350 中 73 題（59 extract/14 compute）之來源報表在 D_fin v3 train | `scripts/check_qa_overlap.py` → `docs/results/qa_overlap_dfin.json` |
| 12-03 | 顯著性檢定：文件層級成對 bootstrap（B=10,000）、exact McNemar、族內 Holm；乾淨子集（277 題）。修正 Holm 調整錯欄 bug | `scripts/stats_items.py` → `docs/results/E_stats.{md,json}` |
| 12-03 | 圖 1 流程圖、所有圖 600 dpi png+pdf | `scripts/fig1_flowchart.py`、`paper_figures.py` |
| 12-03 | 依已出版 DSS 範文（MarketToM, DSS 212, 2027）對齊格式：Elsevier 數字引用（63 筆）、單段摘要、Introduction 無小節、句首大寫標題 | `scripts/apa_to_numeric.py` |
| 12-03 | 投稿包：匿名稿、標題頁、Highlights、Cover letter、圖檔；匿名性檢查通過 | `paper/dss/submission/`（gitignored） |
| 12-03 | 標題頁字數修正（第 1–7 節約 6,400 字）；修正英文稿三處過時交叉引用（§2.6／附錄 D 的「Section 1.1」、§4.3 的「Section 7」）；產出完整繁體中文版（參考文獻維持英文 Elsevier 格式；33 頁） | `paper/dss/MANUSCRIPT_DSS_ZH.md`、`submission/1_Manuscript_anonymized_ZH.docx`（gitignored） |

主要統計結論（供 DSR 評估章節）：中文 PPL vs base：E1 −4.11% [−4.67, −3.55]，E2 +10.29%，E3 +6.72%（p_Holm<0.001）；E2/E3 較 E1 高 15.0%/11.3%。英文 PPL 各模型約 −73%（模板學習）。QA：E1 = base；E2/E3 僅 0/5、0/6 不一致對，n.s.

---

## 3. 決策總表（使用者決策，DSR「設計者選擇」證據）

| # | 日期 | 決策 | 理由 | 影響 |
|---|---|---|---|---|
| D1 | 09-26 | 12B → Gemma-4-E4B-it | 12B 不可行 | 全部實驗重做 |
| D2 | 09-27 | 沿用 12B E1-full 自適應 ε + 提前停止 | 可比性 | ε 早觸底（失敗機制一環） |
| D3 | 09-27 | 全紀錄推 GitHub | 可追溯性 | hourly sync |
| D4 | 09-29 | moving z*（選項 A） | fixed z* 使 NT 永不觸發 | 學習目標語義改變 |
| D5 | 10-01 | 每步控制 | 25 步檢查必違反 | 觸發高增益迴路 |
| D6 | 10-01 | 不修 Structuring 偏離，照跑觀察 | 保留觀察 | 失敗機制可分析 |
| D7 | 10-04 | 維持 12B 提前停止規則 | 不改協定 | E3 不易停 |
| D8 | 10-10 | D_fin v2 只用完整資料 | 不完整資料傷推理 | 資料切換 |
| D9 | 10-10 | 續跑原 E3（非從 0） | 保留歷史 | 混合資料史 |
| D10 | 10-13 | D_fin v3 表格完整、保留敘述 | 品質 | 第二次切換 |
| D11 | 11-03 | E3 結束於 2500，保留全部 | 不收斂 | 轉跑 E1/E2 |
| D12 | 11-24 | E2 結束於 1550 | 對齊 E1 | step-matched 比較 |
| D13 | 11-24 | E5 僅 GX10 | 研究範圍 | 單機可行性 |
| D14 | 11-27 | 不做人工專家評估 | 資源 | 列為限制 |
| D15 | 12-03 | 投 DSS、依 MarketToM 格式 | 期刊適配 | 數字引用 |
| D16 | 12-03 | 本稿聚焦演算法；DSR 論文延後，過程全記錄 | 分篇 | 本檔 |
| D17 | 12-17 | DSS 審查式批評（大修）→ 本輪只補：TMMLU+ 遺忘檢查、金管會裁罰案決策任務（FinKD 共用 365 案）、E2-gaincap 400 步；E2-fix、多種子、LoRA/中間層基線列為未來研究 | GPU 成本（全做約 30 天）；先釐清 β/ζ 增益 vs ε 時機 | `scripts/run_dss_revision.sh`、tmux g4rev |
| D18 | 12-17 | 吞吐量以 2.04× 為準（同步驟 202–222、同設定：1,071–1,120 s → 524–548 s/步）；2.26× 為早期單點誤記 | 數字核對 | `runs/E3-full/metrics*.jsonl` |
| D19 | 12-17 | 格式錯誤（表 3/7 欄位、z*.**、圖 1 未引用）由網頁版處理，本機稿不動 | 使用者決定 | — |
| D20 | 12-18 | 補 E3 的 TMMLU+ 與裁罰決策任務(E2-gaincap 後自動接續) | 審稿可能要求四模型一致;E3 排除理由原依 §3.6「補充觀察」 | tmux g4e3、`scripts/run_e3_forgetting_after_gaincap.sh` |

---

## 4. 可供 DSR 論文使用的反思素材（暫記，非結論）
- **設計原則候選**：學習目標的參考點語義（fixed vs moving）決定控制系統是否可運作；控制頻率須與每步 drift 尺度匹配；結構增長須限制新通道增益（β），否則形成正回饋；暖身期應暫停結構控制。
- **評估方法**：PPL 改善不等於任務改善（英文 −73% 為模板學習）；需洩漏稽核與成對檢定。
- **人工物演化**：資料建構器 v1→v3 本身是 build–evaluate 迭代。
- **增益的來源（12-17 分析）**：Node-Adding 原式 (17)–(19) 的下行權重 = 殘差/啟動值，啟動值 ∝ βζ，故新通道對輸入的有效敏感度 ≈ 偏差/ζ，與 β 無關——高增益是「隔離間距 ζ 小」的內生結果，不只是實作的 β = 4/ζ。E2-gaincap 以「新通道 ‖down‖·‖gate‖ ≤ 原始通道 0.99 分位」拒絕過高增益的新增，檢驗迴路是否消失。
- **環境限制**：硬體韌體狀態（PD wedge）可使可行性估計偏差 >2×。

## 5. 證據索引
- 協定與參數：`docs/EXPERIMENT_PROTOCOL_E4B.md`（§2b–2h、§6b–6c）、`docs/PARAMETERS_E4B.md`、`docs/RESUME_NOTE.md`
- 執行封存：`runs/*/ARCHIVE.md`、`runs/*/metrics*.jsonl`（含 discarded 列）
- 結果：`docs/results/`（E123 比較、E4、E5、final_eval、E_stats、qa_overlap、items/）
- 文獻：`paper/dss/lit/`（本機）
- git log：所有設計 commit（非 "records:" 者）為決策時間戳

---
*維護規則：之後任何設計決策、實驗、評估或論文修訂，均追加於對應段落（附日期與證據路徑）。*
