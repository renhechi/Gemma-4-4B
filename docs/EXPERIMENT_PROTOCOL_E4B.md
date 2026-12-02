# LGDSRFPA 實驗程序 — Gemma 4 E4B 版(取代 Gemma 3-TAIDE-12B)

依據:`proposal_gemma3.pdf` 第三章(演算法、式 6–22、Algo 1–7)與 `experiment design.pdf` 第四章(ED §4.1–4.10)。
本文件只替換基底模型並把 ED 的每一項觀測落成可執行程式;**不更動方法邏輯**。

## 1. 模型替換對照

| 項目 | 原設計(12B) | 本版(E4B) | 說明 |
|---|---|---|---|
| 基底模型 | Gemma-3-TAIDE-12b-Chat | `google/gemma-4-E4B-it` | Gemma 4 無純「4B」,E4B(effective 4B)為對應尺寸;選 -it 以對齊原設計之 Chat 模型,使 §4.9 專業人士問答評估可行 |
| 層數 / 可訓練層 | 48 / 第 48 層 | 42 / 第 42 層(index 41) | 「最後一層 Gated FFN」語意不變 |
| d_model / p | 3840 / 15360 | 2560 / 10240 | Gemma4TextMLP(GELU-tanh gated) |
| 可訓練參數 N | 177M | 78.64M | 3 × d × p |
| D* = 20 × N | 3.54B | **1.573B tokens** | 同一 Chinchilla 規則 |
| 資料量檢查點 | 0.25/0.50/0.75 D* | **0.25/0.50/0.75/1.00 D*** | ED §4.4 建議版(含 0.75) |

## 2. 資料(以現有資料開始)

`scripts/build_dfin.py` → `data/dfin/`(已完成)

- 來源:gemma3_pretrain_data 新聞、TWSE ESG(文字+OCR)、股東會年報(annual,現已 4.2GB)、邵汶學術、法規×4、保險法規×4、金管會裁罰×2、財經新聞、EDGAR 英文(上限 12%)。
- 清理:CJK 字間空白移除(修正 v5 的「安 能 聚」斷字問題)、全域 sha1 去重、排除 FinKD ppl_heldout(130 篇)。
- **結果:940,105 篇;train 1.958B tokens(≥ D*,不需重複 epoch);val 9.9M tokens(固定)。**
- 組成(token):annual 77.6%、news 8.3%、edgar 6.6%、esg+ocr 6.8%、學術 0.5%、法規/裁罰 0.2%。
  → 年報占比高是「現有資料」的實況;若需平衡,可於 build_dfin 加 annual 上限重建(不影響程式)。
- 訓練順序於建檔時固定(seed 42),訓練依序消耗 ⇒ **tokens_seen 即累積 corpus dose**,E1/E2/E3 看到完全相同的資料序列。

## 2b. D_fin v2(2026-10-10 起使用;使用者決定「只用完整資料,不完整資料影響 reasoning」)

- 檢查發現 v1 年報(占 78% tokens)約 77% 的 chunk 是**破碎 PDF 表格**(一格拆成多行、金額與科目脫離;純數字行 44.8%、重複行 33%)。
- `scripts/build_dfin_v2.py` → `data/dfin_v2/`:
  - 完整性過濾:非表格行中純數字/符號 > 30% 或平均行長 < 8 字 ⇒ 丟棄(年報丟棄 485,576 chunk、保留 148,611)
  - 559 份年報改用保留表格結構的 relayout 版(`annual_relayout.jsonl`,`科目 | 金額 | …`)並取代舊文字層版本
  - 以行邊界切 chunk(不切斷表格列/句子);移除控制字元、壓縮版面空白
  - 安全 normalization:NFC、全形英數→半形、數字中的全形千分位/小數點→ASCII、特殊/全形空白→空白、移除零寬字元;**不用 NFKC**(會把中文全形標點轉半形)
- 結果:385,899 篇,**train 0.718B tokens**(< D* 1.573B,超過 0.46 D* 會進入第二輪)、val 3.7M。
- v1 上的 E3-full(step 0–1258)封存為 `runs/E3-full_dfin_v1`;E3-full 於 2026-10-10 05:47 以 v2 從 step 0 重新開始。E1/E2 亦將使用 v2。

## 2c. D_fin v3(2026-10-13 起,step 1600 切換;使用者:「有表格的部分一定要完整的表格,而不是全部的 data 僅是表格」)

- v2 以整個 chunk 判斷(破碎行 < 30% 即保留),導致散文 chunk 中夾帶的破碎表格仍有約 35%。
- `scripts/build_dfin_v3.py` → `data/dfin_v3/`:
  - `excise()`:逐行分類(片段=純數字/符號或 ≤3 字;短行=≤12 字無句末標點;散文;表格列 `|`),含 ≥4 個片段行的「片段/短行」連續區段視為破碎表格整段切除,保留前後散文;頁碼行移除
  - `chunk_tables()`:連續表格列為一個表格區塊、不切斷;超長表格按列切分並重複表頭,每段皆完整
  - 最終檢查:仍含連續 ≥3 片段行的 chunk 丟棄
- 結果(4,000 chunk 抽樣,嚴格偵測):**散文 91.3%、完整表格 5.2%、破碎 3.5%(多為 OCR 雜訊誤判)**;v2 為 58.9% / 6.1% / 35.0%。
- 447,952 篇,train **0.819B** tokens、val 4.2M。
- 切換:`scripts/switch_data_at_ckpt.sh 1600 data/dfin_v3`(step 1600 checkpoint 寫入後停止→改 config→續跑;trainer data_switch 邏輯自動從 v3 開頭讀、重設 L_val 狀態)。

## 2d. E3-full 結束、改跑 E1/E2(2026-11-03,使用者決定)

- E3-full 以 **step 2500** 結束(`runs/E3-full/final_step2500.pt`;資料歷程 v1 0–1200、v2 1200–1600、v3 1600–2500)。
- 結束時狀態:v3 上 L_val 以 8-eval 區塊平均持續緩降(2.7001 → 2.6783 → 2.6691 → 2.6605 → 2.6532),**屬緩慢收斂而非發散**;
  early stop 未觸發(下降幅度已小於 eval 雜訊 ±0.01),Structuring 迴圈使 p 達 22,608(2.2×)、速度降至 ~315 tok/s。
- E1-full、E2-full 自 step 0 起**全程使用 dfin_v3**(與 E3 的混合資料歷程不同 — 比較 E1/E2/E3 時需註明,建議以 v3 上同 token 量的 L_val 比較)。

## 2e. E5 範圍(2026-11-24 研究決定)

AI-Stack(AMD MI300/ROCm/DeepSpeed)軌道**不採用**;E5 僅報告 ASUS GX10 單機軌道(`scripts/e5_feasibility.py` → `docs/results/E5_feasibility.md`):
各實驗 can-run、tok/s、GPU 記憶體峰值、實際訓練時間、續跑次數,以及執行環境事件(PD 控制器卡死、GPU 共用、網路中斷、結構成長造成的減速)。

## 2f. E4 細粒度劑量反應(2026-11-26)

`scripts/e4_dose_analysis.py` → `docs/results/E4_dose_response.md`、`E4_dose_curve.{csv,png}`。原設計 4 個 dose 點;因 E1 於 0.258 D* 早停、E2 同點結束、E3 於 0.417 D* 結束,0.5 D* 以上無觀測,改以每 25 步的 L_val(每點 0.00417 D*)為劑量觀測。E3 依資料版本分段(v1/v2/v3,各自 val 集不同),與 E1/E2 比較只用 E3-v3 段(以該段 v3 tokens 計 dose;進入 v3 時結構已 p≈17.5k)。

主要觀察(v3 val 集):
- E1:90%/95%/99% 改善分別在 0.062/0.104/0.188 D*;|ΔL| 平滑指數衰減(半衰期 0.036 D*),L_val 從未回升,0.25 D* 附近跌破 1e-3 → 早停。最後 0.05 D* 邊際改善僅 0.0024。
- E2:0.10 D* 前與 E1 幾乎重疊(甚至略低),0.10 D* 後落後並擴大至 +0.07–0.08;|ΔL| 停在 0.003–0.02 鋸齒(23% 的 eval L_val 回升),不跌破門檻 → 早停規則在 E2/E3 無法觸發的原因是迴圈造成的震盪,而非仍有大幅改善空間。
- E3-v3:900 步(0.15 D*)僅 2.708 → 2.648;49% 的 eval L_val 回升,ΔL 不衰減。
- 結論:在本設定下 corpus dose 的效益集中在前 ~0.1 D*;0.25 D*(≈20 × N_FFN × 0.25 ≈ 5 tokens/參數)已達 E1 收斂,D* 上限未被需要。

## 2g. 最終評估之 PPL 量測修正(2026-11-26)

D_fin 以 EOS 串接、**無 BOS** 打包,訓練序列皆不以 BOS 開頭。`eval_final.py` 原 PPL 以 `add_special_tokens=False` 計算(無 BOS),對 Gemma base 屬分布外輸入(smoke 10 篇:base zh 67.4 / en 104.8;加 BOS 後 7.27 / 15.7)。若只報無 BOS PPL,會把「學會在無 BOS 下運作」誤計為領域改善(E3 無 BOS 9.62 vs 有 BOS 7.86)。**主指標改為有 BOS 的 PPL**(Gemma 標準用法),無 BOS 列為次要欄位 `ppl_*_nobos`。QA 與專家題的生成經 chat template,本來就含 BOS,不受影響。另:`final_step2500.pt` 無 `layer` 鍵,預設最後一層(-1 = 41)。

## 2h. 最終評估結果(§4.9;2026-11-27 完成)

`docs/results/final_eval.json`;PPL 為 FinKD held-out 各 400 篇,有 BOS 為主指標。

| 模型 | p | PPL zh | PPL en | PPL zh(無 BOS) | PPL en(無 BOS) | QA 350 | 抽取 | 計算 |
|---|---|---|---|---|---|---|---|---|
| base | 10,240 | 7.390 | 12.876 | 81.22 | 66.69 | 0.443 | 0.363 | 0.788 |
| E1 | 10,240 | **7.087** | 3.442 | 9.72 | 4.32 | **0.443** | **0.363** | 0.788 |
| E2 | 19,871 | 8.150 | 3.390 | 10.21 | 4.13 | 0.429 | 0.345 | 0.788 |
| E3 | 22,608 | 7.886 | **3.379** | 10.02 | 4.03 | 0.426 | 0.342 | 0.788 |

- zh(有 BOS):只有 E1 優於 base(−4.1%);E2 +10.3%、E3 +6.7% 比 base 差 → Structuring 迴圈加入的高增益 channel 損害一般繁中建模。
- en held-out 全為 EDGAR 10-K 結構化文字,與 D_fin 中 EDGAR 同模板 → en PPL 大降主要是格式學習,非一般英文能力,論文中需註明。
- QA:無任何 run 改善;E2/E3 抽取題略降(−0.018/−0.021),計算題不變。QA context 來自 EDGAR/年報,另有 contamination 註記。
- 專家題:四個模型皆已生成(與 base 0/30 相同);盲評套件 `expert_kit_base_vs_E3/`(依設計)與 `expert_kit_base_vs_E1/`。

## 3. 實驗矩陣(ED §4.6)

| 實驗 | 指令 | 模組 | 主要輸出 |
|---|---|---|---|
| E1 | `--mode E1` | Weight-Tuning only(learning goal 只記錄不介入) | L_train、L_val、gap、violation count |
| E2 | `--mode E2` | + Structuring(Selecting→Isolating→Node-Adding) | repair success、Δp⁺、violation before/after |
| E3 | `--mode E3` | + Network-Tuning(λ‖w‖²、Node-Pruning、rollback) | Δp⁺、Δp⁻、rollback、Fail、λ 軌跡 |
| E4 | (E1–E3 共同產出) | corpus-dose 觀測 | 各 dose 檢查點之 loss、ΔL、gap、plateau 表 |
| E5 | (同上) | GX10 可行性 | tokens/s、peak memory、wall-clock、can run;AI-Stack(AMD)列為本機未執行 |

三者**同一基底、同一資料序列、同一 seed**,皆從原始權重開始(非串接),使差異只來自模組。

## 4. 演算法實作對應

- **Learning goal(式 10)**:z_c = 最後層 Gated FFN 輸出(序列 token 平均);判定 ‖z_c − z*_c‖/‖z*_c‖ ≤ ε(參考集 R = 64 條固定 val 序列,與 L_val 集不重疊)。
  因前 41 層凍結,x_c 永不改變 ⇒ 檢核只需 MLP 前向。
  - **z* 採移動參考(2026-09-29 使用者選 A)**:每次 control 回合結束後,以該回合模組作用後之網路輸出作為新的 z*(Algo 7 Step 4 Feedback)。
    learning goal 因而約束「每 25 步區間內的表示變化量」。原固定 z* = F_L(x; w_0)(v2)在 step 50–125 違反數卡在 62/64、NT 從未啟動、λ 持續衰減,
    即 CPT 下 loss 大幅下降(4.5→2.8)必然使最後層偏離原始表示,固定參考無法作為可接受性準則。
  - 累積偏離原始模型之量仍記錄為 `dev_base_mean`(不作控制訊號),供論文報告。
- **Weight-Tuning(式 11–12,ED §4.2)**:最佳化目標為 L_CLM;AdamW lr 2e-5 cosine(warmup 100)、batch 64×4096 = 262k tok/step、共 6,001 步。
- **調度(Algo 7)**:**每一次 Weight-Tuning 更新後**檢核 learning goal(2026-10-01 起;第三章「每一輪更新後,系統先檢核 learning goal」):
  有違反 → Structuring;ε 自動調整;參考 z* 更新。Network-Tuning(剪枝)與 λ(§4.8,以 25 步窗口內是否違反/是否修復判定)每 25 步一次。
  原每 25 步檢核一次時,區間內漂移 ≈ 0.005/步 × 25 ≈ 0.12–0.14 ≫ ε(0.014),64/64 違反、每輪只修 2 個、NT 從未執行 → 改為逐步檢核。
- **Selecting(式 13–15)**:κ = 違反樣本中 δ 最小者。
- **Isolating(式 16)**:在 R 的池化輸入 x̄ 空間中搜尋 γ(T=32 次),使 γᵀ(x̄_c − x̄_κ) < −ζ ∀c≠κ。
  *調整:採單側隔離* — 單一 gated channel 沿 γ 為單調,無法實作式 16 的雙側夾擠;單側條件仍保證新 channel 對 κ 以外樣本近乎不激活。
- **Node-Adding(式 17–20)**:gate row = βγ、gate bias = β(ζ − γᵀx̄_κ)(式 18;因 HF MLP 無 bias,本版為 gate/up 加入 bias,原 channel bias=0 ⇒ 初始函數完全不變)、up = 常數 1;
  down column 依式 19 以 (z*_κ − z_κ)/ā_κ 修正偏差最大之分量直到殘差 ≤ 0.5ε,其餘分量為 0(式 20)。
  加入後若 κ 未修復或總違反數未下降 → rollback。
- **Network-Tuning(式 21–22、Algo 5/6、ED §4.8)**:E3 於無違反時對 loss 加 λ‖w‖²;以 saliency(‖W_down[:,h]‖·mean|a_h|)由小到大一次剪 32 個 channel;
  剪後仍滿足 learning goal → 接受(Δp⁻),否則回復 Snapshot(Fail+1);Fail ≥ F_max(5) 結束該輪。後續 Weight-Tuning 即在 L_N 下進行。
- **λ 排程(ED §4.8)**:無違反且 L_val 未惡化 → λ×1.05;違反但修復成功 → 維持;違反持續或 L_val 惡化 → λ×0.7;範圍 [1e-8, 1e-4]。
- **優化器狀態**:結構改變時 AdamW 動量按 channel 重新對應(保留存活 channel 的 m/v),非整體重置。
- **停止規則(2026-09-27 使用者決定,沿用 12B E1-full 模式)**:
  - 上限:**D* = 20 × N_FFN**(Chinchilla scaling law;N_FFN 於啟動時由模型實算 = 3·2560·10240 = 78.64M → 1.573B tokens = 6,001 步)。
  - **Early stop**:L_val 每 25 步評估一次(12B 為 20),|ΔL_val| < 1e-3 連續 3 次 → 停止,另存 `stop_<frac>Dstar.pt`;warmup(100 步)前不停。
  - 安全停止:NaN、L_train EMA > 5× 最佳、L_val > 5× 最佳。
  - 註:此為對 ED §4.7「early stopping 不介入主觀測」之修正 — 在 GX10 算力限制下,以 plateau 決定實際觀測到的 dose,D* 為理論上限;論文中需說明此偏離。
- **ε 自動下降(沿用 12B E1-full)**:ε 由 0.015 起,每次 learning-goal 檢核若無違反則 ε ← max(0.005, 0.95ε),一出現違反即維持。
  避免固定 ε 過寬(v0 用 0.02,前 25 步漂移僅 0.006,E2/E3 永不觸發)或過窄;ε 軌跡記錄於 metrics(`epsilon`)。

## 5. 執行程序(ED §4.10)

```bash
cd ~/gemma4_pretrain
# 0) 元件檢查(已通過:loss 差 3e-5、結構操作前後輸出差 0、optimizer state 對應正確)
conda run -n gemma3_env python3 scripts/test_components.py
# 1) 前導篩選 smoke(ED §4.7:決定 ε;觀察 dev 分佈)
conda run -n gemma3_env python3 scripts/train_lgdsrfpa.py --mode E3 --experiment E3-smoke \
    --max-steps 20 --micro-batch 2 --grad-accum 2 --control-interval 5 --eval-interval 10 --n-val 8 --n-ref 16
# 2) 正式:E3 → E1 → E2 依序(可中斷續跑)
nohup bash scripts/run_chain.sh > logs/chain.log 2>&1 &
# 2b) 紀錄自動推 GitHub(每小時:分析表/圖 + metrics + logs → renhechi/Gemma-4-4B)
tmux new-session -d -s g4sync "bash scripts/sync_github.sh"
# 3) 分析(E4 dose/plateau 表、模組統計、E5 可行性表、曲線圖 → docs/results/)
conda run -n gemma3_env python3 scripts/analyze_runs.py E1-full E2-full E3-full
# 4) 最終評估(一次):PPL、數值 QA、專業人士盲評包
conda run -n gemma3_env python3 scripts/eval_final.py --ckpt runs/E1-full/dose_1.00.pt \
    --ckpt runs/E2-full/dose_1.00.pt --ckpt runs/E3-full/dose_1.00.pt --expert-kit
```

輸出:`runs/<exp>/metrics.jsonl`(每步 + 每次 eval 一列)、`runs/<exp>/dose_{0.25,0.50,0.75,1.00}.pt`(只存最後層 MLP,約 160MB)、
`docs/results/{curves.png, dose_table.md, module_table.md, feasibility.md, final_eval.json, expert_kit/}`。

## 6. 評估(ED §4.9)

- CLM loss:所有 checkpoint(主指標)。
- 自動評估:FinKD held-out PPL(zh/en)、qa_benchmark_350_zh(數值抽取/計算)。注意:QA context 來自 EDGAR/年報,可能與 D_fin 重疊 → 報告時需附 contamination 註記(可沿用 gemma3 track 的 flag_contamination.py)。
- 2026-11-26 執行:base、E1(`stop_0.2583Dstar.pt`)、E2(`stop_0.2583Dstar.pt`)、E3(`final_step2500.pt`),結果 `docs/results/final_eval.json`、專家題答案 `final_eval_expert_answers.json`(四個模型皆生成,可另做 base vs E1 kit:`--kit-pair base,E1`)。
- 專業人士:**只一次**,base vs E3 最終模型,30 題(eval/expert_questions.jsonl,6 類,請審閱修改),A/B 隨機匿名 + 5 構面 rubric。
- AI 輔助 rubric 評分:可選,限中間 checkpoint,論文中表述為「AI 輔助判讀」。

## 6b. Structuring 實作與第三章公式之差異(2026-10-01 記錄,使用者決定維持現狀續跑)

| 項目 | 計畫書 p.30(式 16–19、圖 3-1) | 本實作 |
|---|---|---|
| 式 17 gate 權重 | w_p^H = γ | β·γ,β = 4/ζ(為使單一 channel 一次精確修復 κ) |
| 式 17 up projection | gate 與 up 皆為 γ | up 權重 0、bias 1(常數) |
| 式 18 bias | −ζ − γᵀx^κ | β(ζ − γᵀx̄^κ)(單側形式) |
| 式 16 隔離條件 | 雙側 \|γᵀ(x^c − x^κ)\| > ζ | 單側(κ 位於投影極端) |
| 式 19 down 權重 | 殘差 / ζ | 殘差 / 實際 activation ā_κ |
| 圖 3-1 Structuring | Node-Adding 後執行 Weight-Tuning(finite repair)再判定接受 | 加入後立即判定;finite repair 由後續一般 Weight-Tuning 承擔 |

**觀察到的現象(E3-full step 220–274)**:逐步檢核啟動後,新增 channel 因 β 放大而具高增益 → grad_norm 由 0.25 升至約 2(同資料、同 lr、少量新增之對照版本維持 0.25–0.35)→ 每步漂移上升 → 違反增加 → 每步新增達上限 8 個、出現未修復違反(自我強化迴圈)。
使用者決定:**不修改,維持現狀跑至 early stop**,此迴圈作為實驗觀察紀錄;論文需註明上表差異。

## 6c. Early stop 判定(2026-10-04)

step 450–600 之 ΔL_val 在 0.0036–0.0124 間跳動(評估雜訊約 ±0.004,大於門檻 1e-3)。已提出移動平均判定之替代方案;**使用者決定維持 12B E1-full 規則不變**(\|ΔL_val\| < 1e-3 連續 3 次),若未觸發則以 D* 為上限。

## 7. 已知問題 / 待決

**執行時間分析(2026-09-27)**:與 student-4B direct-CPT(246M tok / 5.3 天 / ~539 tok/s)相比,本實驗 token 量 6.4×(20× 以 78.6M FFN 參數計,而非 14M LoRA 參數),
且每 token 需走完 41 層凍結 forward + 262k lm_head(只開最後層不省 forward)。seq 1024 實測僅 +7%(272 vs 255 tok/s @650MHz)→ 保留 4096,GPU 修復後重測(`scripts/bench_seqlen.py`)。
重開機後 `@reboot scripts/boot_resume_g4.sh` 自動續跑 chain + sync;12B E1 的 @reboot 已註解停用(備份 logs/crontab_backup_20260927.txt)。


1. **GX10 GPU 時脈卡在 ~650 MHz(最高 3003)**:bf16 matmul 僅 3.7 TFLOPs,訓練 ~250 tok/s ⇒ 1.573B 需 ~70 天。
   溫度正常、無 lock,SW Power Capping 計數持續累加、開機已 27 天。需 sudo:`sudo nvidia-smi -rgc` 或重開機後重測
   (`scripts/profile_speed.py`)。正常時脈預期提升 10× 以上。12B 軌道的 105 tok/s 很可能也受此影響。
2. z* 由固定改為移動參考(見 §4);v2(固定 z*)step 101–128 紀錄存於 `runs/E3-full/metrics_discarded_steps101-128_fixedref.jsonl`,自 step-100 checkpoint 續跑。
3. ε 改為自動下降(0.015 → 下限 0.005),見 §4。v0(固定 ε=0.02)於 step 25 停止並封存為 `runs/E3-full_v0_eps0.02/`。
3. 年報占 D_fin 77.6%,是否設上限重建,屬研究設計決定。
