# 學習目標導向結構調控之單層再預訓練:以 Gemma-4-E4B 於繁體中文金融語料之受控實驗

# Learning-Goal-Driven Structural Regulation for Single-Layer Further Pretraining: A Controlled Study with Gemma-4-E4B on Traditional-Chinese Financial Corpora

〔作者姓名〕¹ 〔共同作者〕²
¹ 國立政治大學資訊管理學系　² 〔單位〕
通訊作者:〔姓名〕,〔電子郵件〕

---

## 中文摘要

**研究目的**:大型語言模型(LLM)於繁體中文金融領域進行再預訓練(further pretraining, FPT)時,面臨語料異質、監理語境差異與運算資源受限等問題。主流 FPT 僅以平均語言建模損失驅動參數更新,缺乏樣本層級之可接受性控制,亦未將結構調整納入訓練流程。本研究將學習目標導向結構調控再預訓練演算法(Learning-Goal-Driven Structural Regulation Further Pretraining Algorithm, LGDSRFPA)實作於單層 Gated FFN,並以受控實驗檢驗其三個模組(Weight-Tuning、Structuring、Network-Tuning)之實際效果。

**研究方法**:以 Gemma-4-E4B-it 為基底,凍結前 41 層,僅開放第 42 層 Gated FFN(7,864 萬參數)。learning goal 定義為參考樣本於該層輸出表示之相對偏差 ‖z_c − z*_c‖/‖z*_c‖ ≤ ε,作為 Structuring(通道擴展)與 Network-Tuning(正規化與通道剪枝)之觸發條件;損失函數仍為因果語言建模損失。實驗包含 E1(僅 Weight-Tuning)、E2(加入 Structuring)、E3(完整 LGDSRFPA)、E4(細粒度語料劑量反應)與 E5(單機可行性),以 0.82B tokens 之繁體中文金融語料於單台 ASUS Ascent GX10 執行,並以 Chinchilla 比例 D* = 20 × N_FFN = 1.573B tokens 為資料量上限。

**研究結果**:(1)僅 Weight-Tuning 之 E1 於 0.258 D* 觸發早停,驗證損失 2.563,為三者最佳;E2 於相同資料量為 2.645(+0.082)。(2)E1 與 E2 於前 70 步逐位元相同;差異源於 learning-rate warmup 期間每步表示漂移超過已收斂至下限之 ε,使 Structuring 自第 71 步起持續觸發。E1 於第 214 步自然回到可接受狀態;E2 則因新增之高增益通道使梯度範數由 0.3 升至約 12、漂移持續高於 ε,形成自我強化迴圈,通道數由 10,240 增至 19,871,而可接受率維持於 0.08 左右。(3)Network-Tuning 以「無違反」為前提,E3 於 2,500 步中僅執行 3 輪,剪除 160 個通道,λ 降至下限。(4)語料劑量效益集中於前 0.1 D*:E1 於 0.062/0.104/0.188 D* 分別達成 90%/95%/99% 之損失改善。(5)於留出集,僅 E1 之繁中困惑度低於基底(7.087 對 7.390,−4.1%);E2/E3 高於基底;數值問答正確率均未提升。另發現訓練語料不含 BOS 時,未加 BOS 之困惑度評估會將基底困惑度高估約十倍,造成虛假之領域增益。

**研究結論**:以表示偏差作為可接受性準則之結構調控,其控制門檻必須相對於 Weight-Tuning 之自然漂移校準;若門檻於 warmup 前收斂,結構模組將回應暫態而非真實之學習缺口,並因新增通道之增益放大漂移而無法自行終止。本研究提供該類閉環 FPT 方法之首份完整受控證據、失效機制與可檢驗之修正方向。

**關鍵詞**:再預訓練、單層調整、Gated FFN、結構調控、通道擴展與剪枝、繁體中文金融語料、Scaling Law

---

## Abstract

**Purpose** — Further pretraining (FPT) of large language models on Traditional-Chinese financial text faces heterogeneous corpora, jurisdiction-specific regulatory language, and limited compute. Mainstream FPT drives updates by the average language-modeling loss only, without a sample-level acceptability control and without integrating structural change into training. We implement the Learning-Goal-Driven Structural Regulation Further Pretraining Algorithm (LGDSRFPA) on a single gated feed-forward network (FFN) layer and test its three modules—Weight-Tuning, Structuring, and Network-Tuning—in a controlled study.

**Design/methodology/approach** — Starting from Gemma-4-E4B-it, we freeze the first 41 decoder layers and train only the gated FFN of layer 42 (78.6M parameters). The learning goal is the relative deviation of the layer's output representation on a reference set, ‖z_c − z*_c‖/‖z*_c‖ ≤ ε; it triggers Structuring (channel expansion) and Network-Tuning (regularization and channel pruning), while the causal language-modeling loss remains the optimization objective. Experiments E1 (Weight-Tuning only), E2 (+Structuring), E3 (full LGDSRFPA), E4 (fine-grained corpus-dose response), and E5 (single-machine feasibility) use a 0.82B-token Traditional-Chinese financial corpus on one ASUS Ascent GX10, with a Chinchilla-ratio budget D* = 20 × N_FFN = 1.573B tokens.

**Findings** — (1) E1 early-stopped at 0.258 D* with the best validation loss (2.563); E2 reached 2.645 at the same dose. (2) E1 and E2 are bit-identical for 70 steps. The gap arises because per-step representation drift during learning-rate warmup exceeds an ε that had already decayed to its floor, so Structuring fires from step 71 onward. E1 returns to full acceptability by step 214 on its own, whereas the high-gain channels added in E2 raise the gradient norm from 0.3 to about 12 and keep drift above ε—a self-reinforcing loop that grows the layer from 10,240 to 19,871 channels while acceptability stays near 0.08. (3) Because Network-Tuning requires zero violations, E3 ran it only 3 times in 2,500 steps (160 channels pruned). (4) Dose benefits concentrate in the first 0.1 D*: E1 reaches 90/95/99% of its improvement at 0.062/0.104/0.188 D*. (5) On held-out text only E1 lowers Chinese perplexity below the base model (7.087 vs. 7.390, −4.1%); E2 and E3 are worse than the base, and numeric QA accuracy does not improve. We also show that when training sequences carry no BOS token, BOS-free perplexity overstates base-model perplexity roughly tenfold and manufactures a spurious domain gain.

**Originality/value** — For structural regulation driven by a representation-deviation criterion, the control threshold must be calibrated against the natural drift of weight updates; a threshold that converges before warmup makes the structural module react to a transient rather than to a genuine learning gap, and the gain of newly added channels amplifies drift so that the loop cannot terminate. We provide the first complete controlled evidence for this class of closed-loop FPT methods, identify its failure mechanism, and derive testable corrections.

**Keywords**: further pretraining; single-layer adaptation; gated FFN; structural regulation; channel expansion and pruning; Traditional-Chinese financial corpus; scaling law

---

## 壹、緒論

### 一、研究背景與動機

大型語言模型已展現高度之文本生成與知識表達能力(Brown et al., 2020; Ouyang et al., 2022)。當模型需適應特定領域時,常見做法為以領域語料進行再預訓練(further pretraining, FPT;亦稱 domain-adaptive pretraining),此做法已被證實可改善領域任務表現(Gururangan et al., 2020)。然而,全參數 FPT 需大量記憶體與分散式訓練基礎設施(Narayanan et al., 2021),對須於本地執行、受資料治理規範限制之國內金融機構而言,往往不可行。

繁體中文金融語料另有三項特性:其一,來源異質,包含年報、新聞、ESG 報告、監理法規與裁罰公文,格式由敘述文字至完整財務報表不等;其二,監理定義與英文語料不同,不宜直接沿用國際金融模型;其三,可取得之高品質語料有限,資料量常不及 scaling law 所建議之規模(Kaplan et al., 2020; Hoffmann et al., 2022)。

參數高效調整方法(Houlsby et al., 2019; Hu et al., 2022)與層凍結策略可降低運算成本,並減少災難性遺忘(Kirkpatrick et al., 2017)。惟此類方法仍以平均損失下降作為唯一學習判準:整體損失下降,不代表每一樣本均已達可接受狀態;且模型結構於訓練中固定,無法針對局部不可接受之樣本進行結構補償,亦無法於模型穩定後移除冗餘結構。

為此,本研究團隊於前期工作提出 LGDSRFPA,將 learning goal 定位為樣本層級之可接受性約束與流程控制條件,並與語言建模損失分工:損失函數提供參數更新方向,learning goal 決定何時啟動結構擴展(Structuring)與結構精簡(Network-Tuning)。原設計以 Gemma 3-TAIDE-LX-12B 為對象,僅開放第 48 層 Gated FFN。由於 12B 模型於單機環境之訓練速度(約 105 tokens/s)不足以於合理時間內完成完整實驗矩陣,本研究將同一方法移植至 Gemma-4-E4B,並以完整之受控實驗回答方法是否如預期運作。

### 二、研究問題

- **RQ1(模組效果)**:於相同資料、相同種子與相同訓練設定下,加入 Structuring(E2)與完整 LGDSRFPA(E3)是否較僅 Weight-Tuning(E1)獲得更低之驗證損失與更高之可接受率?
- **RQ2(機制)**:若結構模組未帶來預期效果,其失效機制為何?learning goal 之門檻、參考表示與結構操作如何交互作用?
- **RQ3(資料量)**:於單層 FPT 下,語料劑量增加至何處後驗證損失趨於平穩?Chinchilla 比例所定之 D* 是否為實際需要之資料量?
- **RQ4(可行性)**:此方法能否於單一 128 GB 統一記憶體工作站上完整執行?資源成本為何?

### 三、研究貢獻

1. **實證面**:提供 LGDSRFPA 三模組之首份完整消融證據。E1 與 E2 於前 70 步逐位元相同,使模組差異可被精確歸因。
2. **機制面**:辨識出結構調控閉環之失效機制——ε 於 warmup 前收斂、warmup 暫態觸發 Structuring、新增通道之增益放大漂移,三者形成無法自行終止之正回饋;並指出 Network-Tuning 以「零違反」為前提,在此狀態下幾乎不會啟動。
3. **方法面**:提出四項可檢驗之修正方向(warmup 後校準 ε、依自然漂移分位數設定門檻、新增通道增益上限、以容許比例取代零違反之剪枝前提)。
4. **評估面**:指出 FPT 語料以 EOS 串接而不含 BOS 時,未加 BOS 之困惑度會將基底模型困惑度高估約十倍,產生虛假之領域增益;並提出以加 BOS 困惑度為主指標之評估程序。
5. **實務面**:證明單層 FPT 可於單台 GX10 完成(E1:9.5 日、記憶體峰值 34.2 GiB),並以劑量反應顯示約 0.1 D* 即取得 95% 之損失改善。

### 四、論文架構

第貳節回顧相關文獻;第參節說明方法、模型移植、資料與實驗設計;第肆節報告結果並討論;第伍節說明研究限制;第陸節提出後續研究;第柒節為結論。

---

## 貳、文獻探討

### 一、Transformer、因果語言建模與 Scaling Law

現代 LLM 多採 decoder-only Transformer(Vaswani et al., 2017),以因果語言建模(causal language modeling, CLM)最小化 L_CLM = −Σ_t log p(x_t | x_<t; w)(Brown et al., 2020; Touvron et al., 2023)。Kaplan et al.(2020)指出損失與參數量、資料量及計算量呈冪次關係;Hoffmann et al.(2022)進一步指出運算最適之資料量約為參數量之 20 倍(Chinchilla 比例)。惟上述關係係就全模型訓練而言;當僅開放單一模組時,可學習之函數空間受凍結層限制,實際所需資料量是否仍遵循 20 倍比例,尚缺乏實證。CLM 提供之為平均意義下之訓練目標:整體損失下降,不必然表示每一樣本均已達可接受範圍,此為本研究引入樣本層級 learning goal 之出發點。

### 二、Transformer 之層級表示與 Gated FFN

BERTology 研究指出,Transformer 各層承載不同抽象程度之知識,由句法逐步走向語意(Tenney et al., 2019; Rogers et al., 2020),且後續訓練可能造成既有知識之遺忘(Wallat et al., 2020)。前饋網路(FFN)被證實具類似鍵值記憶之功能(Geva et al., 2021),特定知識可定位於特定 FFN 神經元(Dai et al., 2022),並可透過局部修改特定層之 MLP 編輯事實(Meng et al., 2022)。GLU 系列之門控 FFN(Shazeer, 2020)已為 Gemma 等模型之標準設計,其中介通道可視為由 gate 控制之表示單元,使「新增或移除通道」成為可操作之結構介面。凍結之 Transformer 中間層亦被證實可作為可重用之表示資源(Lu et al., 2022; Pang et al., 2023; Jadouli & El Amrani, 2025)。

### 三、再預訓練、層凍結與參數高效調整

領域再預訓練可改善領域任務(Gururangan et al., 2020),但持續預訓練伴隨學習率重新暖身(re-warming)造成之損失暫態與遺忘問題(Gupta et al., 2023; Ibrahim et al., 2024; Luo et al., 2023)。Adapter(Houlsby et al., 2019)與 LoRA(Hu et al., 2022)以少量新增參數達成適配;層凍結則保留預訓練表示並降低遺忘風險(Kirkpatrick et al., 2017)。此類方法之共同點為「結構固定、以損失為唯一判準」。

### 四、網路成長與剪枝

建構式神經網路自 Cascade-Correlation(Fahlman & Lebiere, 1990)與資源配置網路(Platt, 1991)起,即以「遇到無法學習之樣本時新增隱藏單元」為核心思想;Net2Net(Chen et al., 2016)與 GradMax(Evci et al., 2022)則於深度網路中實現保持函數不變之擴展。另一方面,剪枝研究由幅度剪枝(Han et al., 2015)發展至 LLM 之結構化剪枝(Frantar & Alistarh, 2023; Ma et al., 2023; Ashkboos et al., 2024)。〔待補:指導教授團隊關於 learning goal、cramming 與 reorganizing 之單隱藏層網路學習演算法文獻,為本研究 Selecting/Isolating/Node-Adding/Node-Pruning 之直接來源。〕既有成長與剪枝方法多為獨立程序,較少以同一可接受性準則同時決定擴展與精簡之時機,亦未見於 LLM FPT 之實證。

### 五、金融領域語言模型

BloombergGPT(Wu et al., 2023)與 FinGPT(Yang et al., 2023)代表金融 LLM 之兩條路徑:大規模混合語料自訓練,與開源模型之輕量適配。兩者均以英文為主;繁體中文金融語料之 FPT,尤其於單機資源下之可行性,研究仍少。

### 六、研究缺口

綜上,現有研究存在三項缺口:(1)缺乏樣本層級之可接受性控制,用以決定 FPT 過程中何時需結構補償、何時可精簡;(2)結構成長與剪枝未與參數更新整合於同一控制邏輯;(3)對此類閉環方法於 LLM 上之實際行為,缺乏受控之消融證據,特別是控制門檻與優化動態(如 warmup)之交互作用。

---

## 參、研究方法

### 一、研究架構

本研究採「方法實作 → 受控消融 → 機制診斷 → 外部評估」之架構。E1–E3 共用同一基底、同一資料序列、同一種子,僅模組不同;E4 由 E1–E3 之評估紀錄產生;E5 記錄單機資源成本;最後以留出集困惑度與數值問答進行一次性外部評估。原設計之金融專業人士盲評已備妥評估套件,惟本文未執行(見第伍節)。

### 二、自 12B 至 4B 之移植

表 1 列出原設計與本研究之對應。Gemma-4-E4B 總參數 7.94B,其中文字模型 7.46B 含 2.85B 之逐層嵌入查表(per-layer embeddings),實際運算之 Transformer 約 3.95B,故稱 E4B(effective 4B)。

**表 1　模型移植對照**

| 項目 | 原設計(12B) | 本研究(4B) |
|---|---|---|
| 基底模型 | Gemma 3-TAIDE-LX-12B | Gemma-4-E4B-it |
| decoder 層數 / 可訓練層 | 48 / 第 48 層 | 42 / 第 42 層(index 41) |
| d_model / 中介通道 p₀ | 3,840 / 15,360 | 2,560 / 10,240 |
| 可訓練參數 N_FFN | 3 × 3,840 × 15,360 = 177.0M | 3 × 2,560 × 10,240 = 78.64M |
| D* = 20 × N_FFN | 3.54B tokens | 1.573B tokens |
| 激活函數 | GELU(gated) | GELU-tanh(gated) |
| 執行環境 | AI-Stack(AMD MI300)+ GX10 雙軌 | GX10 單軌 |

選擇 -it(指令調校)版本,以對應原設計之 TAIDE-Chat 系列。

### 三、形式化定義

令第 L 層(L = 42)Gated FFN 之輸入為 x_c ∈ ℝ^d,輸出為

z_c = F_L(x_c; w) = W_d [ φ(W_g x_c + b_g) ⊙ (W_u x_c + b_u) ],　W_g, W_u ∈ ℝ^{p×d},W_d ∈ ℝ^{d×p}　(1)

其中 φ 為 GELU-tanh。原始 HF 實作無 bias;本研究加入 b_g、b_u 並初始化為 0,使初始函數完全不變,以容納 Node-Adding 所需之偏置(式 5)。因前 41 層凍結,x_c 於訓練中不變,learning goal 檢核只需該層前向計算。

**Learning goal**:以固定參考集 R(64 條驗證序列,與 L_val 集不重疊),令 z_c 為序列之 token 平均輸出,

δ_c = ‖z_c − z*_c‖ / ‖z*_c‖ ≤ ε,　∀c ∈ R　(2)

原設計式(10)為絕對偏差;本研究採相對偏差,使門檻不受表示尺度影響。

**Weight-Tuning**:以 L_CLM 為最佳化目標(原設計式 11 以表示偏差為批次損失,本研究依實驗設計 §4.2,以 L_CLM 為主要最佳化目標),AdamW 更新 w ← w − η∇L_CLM。

**Structuring**:當 ∃c: δ_c > ε,依序執行 Selecting(κ = 違反樣本中 δ 最小者,式 15)、Isolating(搜尋 γ, ζ 使 κ 與其他樣本分離,式 16)與 Node-Adding(新增通道 p ← p+1,式 17–20)。新增後若 κ 未修復或總違反數未下降,則回復(rollback)。

**Network-Tuning**:當全部樣本滿足式(2),於損失加入 λ‖w‖²(式 21),並依顯著度 s_h = ‖W_d[:,h]‖ · mean|a_h| 由小至大嘗試剪除通道;剪除後仍滿足式(2)則接受(p ← p − 32),否則回復快照並 Fail ← Fail + 1;Fail ≥ F_max 時結束該輪。

### 四、實作決策

**(一)參考表示 z\*。** 原設計未明定 z* 之來源。以基底模型輸出為固定參考時,前導實驗顯示:CLM 損失由 4.5 降至 2.8 之過程必然使最後層輸出大幅偏離原始表示(累積相對偏差約 0.77),第 50–125 步違反數停在 62/64,Network-Tuning 從未啟動。故本研究採**移動參考**:每次檢核後,以當前網路輸出更新 z*(對應演算法 7 步驟 4 之 Feedback)。在此定義下,learning goal 約束的是**每次更新之表示變化量**,而非與原始模型之距離。

**(二)檢核頻率。** 每 25 步檢核一次時,區間內之累積漂移(約 0.12)遠大於 ε,64 樣本全數違反。依原設計「每一輪更新後先檢核 learning goal」,改為每步檢核;Network-Tuning 與 λ 調整每 25 步一次。

**(三)ε 排程。** 沿用 12B 前導設定:ε₀ = 0.015,無違反時 ε ← max(0.005, 0.95ε),出現違反時維持。

**(四)Structuring 之實作差異。** 為使單一通道一次精確修復 κ,實作與原式有下列差異(表 2)。此差異於實驗前即記錄,並決定不於實驗中途修改,以保持紀錄完整。

**表 2　Structuring 實作與原式之差異**

| 項目 | 原設計 | 本研究實作 |
|---|---|---|
| 式 17 gate 權重 | w_p^H = γ | βγ,β = 4/ζ |
| up projection | 與 gate 同為 γ | 權重 0、bias 1(常數) |
| 式 18 bias | −ζ − γᵀx_κ | β(ζ − γᵀx̄_κ)(單側) |
| 式 16 隔離條件 | 雙側 \|γᵀ(x_c − x_κ)\| > ζ | 單側(κ 位於投影極端);單一門控通道沿 γ 為單調,無法實作雙側夾擠 |
| 式 19 down 權重 | 殘差 / ζ | 殘差 / 實際激活 ā_κ,修正偏差最大之分量至殘差 ≤ 0.5ε |
| Node-Adding 後 | 有限次 Weight-Tuning 再判定 | 立即判定;修復由後續一般 Weight-Tuning 承擔 |

**(五)λ 排程(learning-goal-aware)。** 25 步窗口內無違反且 L_val 未惡化 → λ ← min(λ_max, 1.05λ);違反但已修復 → 維持;違反未修復或 L_val 惡化超過 0.002 → λ ← max(λ_min, 0.70λ);λ₀ = 1e-6,範圍 [1e-8, 1e-4]。

**(六)優化器狀態。** 結構改變時,AdamW 之一階與二階動量依通道重新對應,保留存活通道之狀態。

### 五、資料

**(一)語料建構。** 原設計之語料庫約 7.5B tokens(SEC 2.18B、臺灣專業資料 5.32B)。本研究以其中可於本機取得之繁體中文金融文本與 EDGAR 財報文字,建構 D_fin。前導分析發現,年報 PDF 之文字層約 77% 為破碎之表格片段(數字與欄位被逐行拆散),此類不完整資料可能損害模型之推理能力。故 D_fin 經三版演進:v1 為原始抽取(1.958B tokens);v2 加入完整性過濾與安全正規化(0.718B);v3 進一步剪除夾雜於敘述段落中之破碎表格片段,並將完整表格保持為單一區塊、跨區塊時重複表頭(0.819B)。

**(二)正規化。** NFC;全形英數字與數字千分位轉半形;移除零寬字元;**不採 NFKC**,以保留中文標點。

**(三)最終語料(v3)。** 447,952 篇文件;訓練 819.2M tokens、驗證 4.16M tokens;組成(token 比例):年報敘述 56.7%、年報完整表格 3.2%、新聞 17.6%、EDGAR 7.9%、ESG 報告 13.9%(含 OCR 7.0%)、法規/保險法規/裁罰/學術 0.7%(法規與保險法規上採樣 4 倍、裁罰 2 倍)。排除與留出評估集重疊之 63 篇。文件以 EOS 串接、依固定順序(種子 42)打包為 4,096 token 序列,故 tokens_seen 即為語料劑量。v3 之 0.819B tokens 約為 0.52 D*,超過部分將重複資料。

### 六、實驗設計

**表 3　實驗矩陣**

| 實驗 | 模組 | 目的 | 主要輸出 |
|---|---|---|---|
| E1 | Weight-Tuning(learning goal 僅記錄) | 純損失驅動基準 | L_train、L_val、gap、違反數 |
| E2 | + Structuring | 違反定位與結構修復 | 修復成功、Δp⁺、違反前後 |
| E3 | 完整 LGDSRFPA | 修復與精簡兼顧 | Δp⁺、Δp⁻、rollback、Fail、λ |
| E4 | 語料劑量反應 | 資料量與損失平穩之關係 | 劑量曲線、平穩區間、邊際改善 |
| E5 | GX10 可行性 | 單機資源成本 | tokens/s、記憶體峰值、時間 |

**共同設定。** AdamW(β = 0.9, 0.95;weight decay 0,正規化以 λ‖w‖² 表示)、學習率 2e-5、warmup 100 步、cosine 降至 1e-6、梯度裁切 1.0、bf16;每步 4 × 16 × 4,096 = 262,144 tokens;上限 6,000 步(= D*)。

**停止規則。** 每 25 步評估 L_val(固定 128 條序列);|ΔL_val| < 1e-3 連續 3 次(第 100 步後生效)即早停。實驗設計 §4.7 原將 early stopping 定位為輔助判讀;因單機算力限制,本研究以平穩判定決定實際觀測之劑量,D* 為理論上限。E2 依研究決定於第 1,550 步結束,與 E1 早停點相同,以進行等劑量比較。

**E3 之執行歷程(混淆因素)。** E3 為最先執行之實驗,其設定與資料隨前導發現而調整:第 1–100 步為固定參考且每 25 步檢核;第 101–200 步改為移動參考;第 200 步起每步檢核(與 E1/E2 相同)。資料於第 1,200 步由 v1 換為 v2、第 1,600 步換為 v3(各版驗證集不同)。E3 於第 2,500 步(0.417 D*)結束。因此,E1 與 E2 構成本研究之**主要受控比較**;E3 作為完整演算法之補充觀察,與 E1/E2 之比較僅使用其 v3 段,並以該段內之劑量計算。

### 七、評估

**(一)訓練指標。** L_train、L_val、ΔL_val、泛化落差(L_val − L_train)、可接受率、違反數、每步漂移、累積偏離基底之程度、p、Δp⁺、Δp⁻、rollback、λ、梯度範數。

**(二)外部評估。** 對基底與三個最終模型:(1)留出集困惑度:繁中與英文各 400 篇,截斷 1,024 tokens;(2)350 題繁中數值問答(抽取 284 題、計算 66 題),貪婪解碼,以數值容差判定。

**(三)BOS 之處理。** D_fin 以 EOS 串接、不含 BOS,訓練序列皆不以 BOS 開頭。若困惑度評估亦不加 BOS,對 Gemma 基底而言屬分布外輸入。本研究以**加 BOS 之困惑度**為主指標(Gemma 之標準用法),不加 BOS 者列為次要指標(第肆節第六小節)。問答之生成經 chat template,本即包含 BOS。

---

## 肆、研究結果與討論

### 一、收斂與可接受性(RQ1)

表 4 彙整三個實驗之最終狀態。E1 於第 1,550 步(406M tokens,0.258 D*)觸發早停,L_val = 2.563。E2 於相同劑量為 2.645,最低值 2.633。E3 於 v3 段之最低值為 2.648,且 L_val 於 49% 之評估點回升,未出現平穩下降。

**表 4　E1–E3 最終狀態**

| 指標 | E1 | E2 | E3 |
|---|---|---|---|
| 結束步數 / 劑量 | 1,550 / 0.258 D*(早停) | 1,550 / 0.258 D* | 2,500 / 0.417 D* |
| L_val(最終 / 最低) | 2.563 / 2.563 | 2.645 / 2.633 | 2.654 / 2.648(v3 段) |
| ΔL_val(最終) | 0.0008 | 0.0076 | 0.0058 |
| 泛化落差 | −0.008 | −0.008 | 0.027 |
| 可接受率(末 10 次平均) | 1.000 | 0.089 | 0.080 |
| ε | 0.005 | 0.005 | 0.0051 |
| p(Δp⁺ / Δp⁻) | 10,240(0 / 0) | 19,871(9,631 / 0) | 22,608(12,528 / 160) |
| rollback | 0 | 2,198 | 5,657 |
| λ | — | — | 1e-8(下限) |
| 梯度範數(中位數) | 0.30 | 9.56 | 25.4(v3 段) |
| 累積偏離基底(dev_base) | 0.771 | 0.772 | 0.767 |

E2 與 E1 之差距並非自始存在。圖 2 與表 5 顯示,至 0.10 D* 前,E2 之 L_val 與 E1 幾乎重疊,甚至略低(0.05 D*:2.852 對 2.875);其後差距擴大,於 0.258 D* 達 +0.082。三者之累積偏離基底均約 0.77,顯示結構模組並未使模型「更接近」原始表示;其效果僅反映於每步漂移與損失。

**RQ1 結論**:於本設定下,加入 Structuring 或完整 LGDSRFPA 未能降低驗證損失,亦未提高可接受率;僅 Weight-Tuning 之 E1 為最佳。

### 二、Structuring 與 Network-Tuning 之行為

**(一)Structuring。** E2 於 1,550 步中有 1,480 步觸發 Structuring,共嘗試 11,829 次修復,其中 9,631 次被接受(81.4%),通道數增加 94%。然而,單次修復之局部成功並未轉化為整體可接受:每輪違反數僅由 64 降至約 57(總計 90,844 → 78,180,−13.9%)。E3 之修復接受率為 68.1%(12,528/18,396),另有 223 次隔離失敗。

**(二)Network-Tuning。** Network-Tuning 以參考集全數滿足 learning goal 為啟動前提。E3 於 2,500 步中僅執行 3 輪(第 25 步,以及第 200 步改為每步檢核後之短暫可接受窗口:第 225 與 250 步),剪除 160 個通道(Fail 累計 12),第 250 步後再未啟動。λ 因窗口內持續違反而由 1e-6 依 ×0.70 規則降至下限 1e-8。換言之,**在 Structuring 迴圈存在時,Network-Tuning 之精簡功能實質上不會發生**,通道數只增不減(圖 2a)。

**(三)計算成本。** 通道成長使吞吐量由 E1 之 494 tokens/s 降至 E2 之 383 與 E3 之 364(中位數),記憶體峰值由 34.2 GiB 增至 36.9 與 37.7 GiB。

### 三、失效機制診斷(RQ2)

E1 與 E2 共用同一程式路徑、資料與種子,差別僅在 Structuring 是否作用。兩者於第 1–70 步之所有紀錄逐位元相同,故差異可精確歸因。圖 2d 與表 5 顯示以下序列:

**表 5　warmup 期間之漂移與 ε(E1 與 E2)**

| 步數 | E1 漂移 | E2 漂移 | ε | E2 之 p |
|---|---|---|---|---|
| 10 | 0.0001 | 0.0001 | 0.0095 | 10,240 |
| 30 | 0.0008 | 0.0008 | 0.0050(下限) | 10,240 |
| 60 | 0.0031 | 0.0031 | 0.0050 | 10,240 |
| 70 | 0.0046 | 0.0046 | 0.0050 | 10,240 |
| 90 | 0.0060 | 0.0073 | 0.0050 | 10,389 |
| 110 | 0.0050 | 0.0080 | 0.0050 | 10,547 |
| 130 | 0.0042 | 0.0077 | 0.0050 | 10,707 |

1. **門檻過早收斂。** warmup 初期學習率極小,每步漂移僅約 1e-4,參考集全數滿足,ε 依「無違反即 ×0.95」規則於約第 30 步即降至下限 0.005。
2. **warmup 暫態觸發。** 學習率於第 100 步前線性上升,每步漂移隨之增加,第 71 步首度超過 ε,兩個實驗同時出現違反。
3. **分岔。** E1 不作結構介入;warmup 結束後漂移自然衰減,至第 214 步回到全數可接受,其後至訓練結束(1,550 步)均無違反,漂移降至約 0.001。E2 則自第 71 步起每步新增通道;因 β = 4/ζ 之增益設計,新增通道對其激活區域具高敏感度,使梯度範數由約 0.3 升至 10 以上(圖 2c),每步漂移反而升高至 0.007–0.03,並持續高於 ε。
4. **正回饋。** 漂移升高 → 違反增加 → 每步新增達上限 8 個 → 增益更高之通道累積 → 漂移再升高。此迴圈不會自行終止,因終止條件(零違反)正是迴圈所破壞者;且 Network-Tuning 之啟動條件亦為零違反,故精簡機制無法介入。

E3 於第 200 步改為每步檢核後,出現相同模式(圖 2,E3 於第 220–274 步之梯度範數由 0.25 升至約 2,其後持續上升)。

**討論**:此結果指出,以移動參考定義之 learning goal 實質上為**每步表示變化量之信賴域**(trust region),而非與目標表示之距離。信賴域之大小必須相對於優化器之自然步長校準;若於 warmup 前(步長最小時)校準,則 warmup 本身即構成違反。此外,結構模組之設計假設「違反源於表示能力不足」,但此處之違反源於優化動態之暫態,新增容量不僅無法解決,反而以其增益放大了暫態。此一機制與持續預訓練之 re-warming 暫態研究(Gupta et al., 2023; Ibrahim et al., 2024)相呼應:FPT 之 warmup 期本即為表示快速變動之區間,任何以表示穩定性為準則之控制器,均需排除或特別處理此區間。

需注意,表 2 之實作差異(特別是 β 增益與缺少 Node-Adding 後之有限次 Weight-Tuning)可能加劇此迴圈;依原式(式 17–19)實作是否可避免,為本研究未能回答、而須以後續實驗檢驗之問題(第陸節)。惟觸發條件(ε 早於 warmup 收斂)與實作細節無關,任何依原式之 Structuring 亦會於第 71 步起被觸發。

### 四、語料劑量反應(E4,RQ3)

原設計以 0.25/0.50/0.75/1.00 D* 為觀測點;因 E1 於 0.258 D* 已平穩,本研究改以每 25 步(0.0042 D*)之 L_val 作細粒度劑量反應(圖 3、表 6)。

**表 6　劑量反應摘要(v3 驗證集;E3 僅計 v3 段)**

| | 達 50% / 90% / 95% / 99% 改善之劑量(D*) | \|ΔL\| 半衰期(D*) | L_val 回升之評估比例 | 最後 0.05 D* 之改善 |
|---|---|---|---|---|
| E1 | 0.013 / 0.062 / 0.104 / 0.188 | 0.036 | 0% | 0.0024 |
| E2 | 0.013 / 0.050 / 0.083 / 0.175 | 0.067 | 23% | 0.0103 |
| E3(v3 段) | 0.042 / 0.104 / 0.146 / 0.146 | 不衰減 | 49% | — |

**表 7　每 0.05 D* 之邊際改善(最低 L_val 差)**

| | 0.00→0.05 | 0.05→0.10 | 0.10→0.15 | 0.15→0.20 | 0.20→0.25 |
|---|---|---|---|---|---|
| E1 | +0.207 | +0.084 | +0.030 | +0.016 | +0.002 |
| E2 | +0.145 | +0.060 | +0.016 | +0.012 | +0.010 |

E1 之 |ΔL_val| 呈平滑之指數衰減(半衰期 0.036 D*),於 0.25 D* 附近跌破 1e-3。E2 之 |ΔL_val| 則停在 0.003–0.02 之間鋸齒震盪,從未跌破門檻;其最後 0.05 D* 之改善(0.010)雖大於 E1,但係由較高之損失水準出發,且伴隨 23% 之回升。故 E2/E3 之早停規則未能觸發,原因為迴圈造成之震盪,而非仍有大幅改善空間。

**討論**:單層 FPT 之劑量效益集中於前約 0.1 D*,0.25 D*(約每參數 5 tokens)即達收斂。Chinchilla 之 20 倍比例係就全模型推導;當 41 層凍結、僅最後一層 FFN 可學習時,模型可表達之函數受上游固定表示限制,所需資料量遠低於 20 × N_FFN。對實務而言,此意味著在單層設定下,資料品質(完整性)之重要性可能高於資料量。

### 五、單機可行性(E5,RQ4)

三個實驗均於單台 ASUS Ascent GX10(NVIDIA GB10、128 GB 統一記憶體)完成,不需分散式訓練、ZeRO 或 offload(表 8)。

**表 8　GX10 資源成本**

| | 實際訓練時間 | tokens/s(中位數) | 記憶體峰值 | 續跑次數 |
|---|---|---|---|---|
| E1 | 228 h(9.5 日) | 494 | 34.2 GiB | 0 |
| E2 | 303 h(12.6 日) | 383 | 36.9 GiB | 1 |
| E3 | 580 h(24.2 日) | 364 | 37.7 GiB | 4 |

執行期間觀察到一項硬體事件:電源 USB-C PD 控制器異常使 GPU 鎖於約 650 MHz / 16 W,需完全斷電(冷啟動)方能恢復;恢復後時脈提升 3.7 倍,而訓練速度僅提升 2.04 倍,顯示部分計算受記憶體頻寬限制(head_dim 512 之全域注意力層無法使用 FlashAttention,以及 262k 詞彙之分塊交叉熵)。所有訓練均可由檢查點續跑,續跑前後之紀錄一致。原設計之 AI-Stack(AMD MI300)軌道依研究決定未執行。

### 六、外部評估

**表 9　留出集困惑度與數值問答**

| 模型 | p | PPL 繁中 | PPL 英文 | PPL 繁中(無 BOS) | PPL 英文(無 BOS) | QA 整體 | 抽取 | 計算 |
|---|---|---|---|---|---|---|---|---|
| 基底 | 10,240 | 7.390 | 12.876 | 81.22 | 66.69 | 0.443 | 0.363 | 0.788 |
| E1 | 10,240 | **7.087** | 3.442 | 9.72 | 4.32 | **0.443** | **0.363** | 0.788 |
| E2 | 19,871 | 8.150 | 3.390 | 10.21 | 4.13 | 0.429 | 0.345 | 0.788 |
| E3 | 22,608 | 7.886 | **3.379** | 10.02 | 4.03 | 0.426 | 0.342 | 0.788 |

1. **繁中困惑度。** 僅 E1 低於基底(−4.1%);E2(+10.3%)與 E3(+6.7%)均高於基底。此與第三小節之機制一致:迴圈新增之高增益通道降低了一般繁中文本之建模品質。
2. **英文困惑度。** 英文留出集全為 EDGAR 10-K 結構化財報文字,與 D_fin 中之 EDGAR 文字屬同一模板。三個模型之英文困惑度均由 12.9 降至約 3.4,主要反映格式學習,而非一般英文能力;此項不宜解讀為領域增益。
3. **數值問答。** 無任何模型提升正確率;E2/E3 之抽取題略降(−1.8 與 −2.1 個百分點),計算題不變。單層 FPT 之語言建模改善,未轉化為數值抽取能力。問答之文本來源與 D_fin 可能重疊,但因無任何提升,汙染不影響此結論之方向。
4. **BOS 之影響。** 若以不加 BOS 之困惑度評估,基底之繁中困惑度為 81.2,E1 為 9.7,將呈現 8.4 倍之「改善」;加 BOS 後之真實改善僅 4.1%,而 E2/E3 甚至劣於基底。此差異源於訓練序列不含 BOS:微調後之模型學會在無 BOS 下運作,基底模型則否。**FPT 研究若訓練語料不含 BOS,應以加 BOS 之困惑度為主指標,或同時報告兩者。**

### 七、綜合討論

**理論意涵。** 第一,learning goal 與損失函數之「控制—優化分工」在概念上成立,但控制門檻之尺度必須內生於優化動態:ε 應相對於自然漂移(例如 warmup 後之漂移分位數)設定,而非以固定下限與單向遞減規則決定。第二,移動參考使 learning goal 由「目標距離」轉為「步長約束」;在 FPT 需要大幅改變表示(本研究累積偏離約 0.77)之情境下,步長約束與損失下降方向存在張力。第三,建構式成長之前提為「違反源於容量不足」;當違反源於優化暫態時,成長是錯誤之回應。第四,以零違反作為剪枝前提,使精簡機制依賴於迴圈之自行收斂,兩模組缺乏獨立之穩定性保證。

**實務意涵。** 對須於本地執行之金融機構而言,單層 FPT 於單台工作站約 9.5 日即可完成,取得約 4% 之繁中困惑度改善;約 0.1 D* 之語料即取得 95% 之改善,使資料蒐集之優先順序可由「量」轉向「完整性與品質」。評估時須注意 BOS 與留出集模板重疊兩項陷阱,以免高估領域增益。

---

## 伍、研究限制

1. **單一種子。** 所有實驗均為單一種子,未報告變異;E1 與 E2 之差距(0.082)遠大於 E1 曲線之評估間波動(後期 <0.002),但仍需多種子驗證。外部評估未保存逐題/逐篇結果,未進行配對統計檢定。
2. **E3 之混淆。** E3 之設定與資料於執行中變更三次,與 E1/E2 不可直接比較;本研究僅以其 v3 段作補充觀察。
3. **實作差異。** Structuring 之實作與原式有表 2 之差異,失效迴圈之強度可能受其影響。
4. **未執行專家評估。** 原設計之金融專業人士盲評(30 題、5 構面)已備妥評估套件(基底對 E3、基底對 E1),本文未執行;故未能評估回答之專業品質、法規語境一致性與幻覺程度。
5. **評估範圍。** 英文留出集與訓練語料同模板;數值問答來源可能與訓練語料重疊;未評估一般能力之遺忘。
6. **資料量。** v3 語料約為 0.52 D*,未觀測 0.5 D* 以上之行為;E1 已於 0.258 D* 平穩,故此限制對主要結論影響有限。
7. **單一架構與單一層。** 僅驗證 Gemma-4-E4B 之最後一層;結論能否推廣至其他層、多層或其他模型,尚待驗證。AI-Stack 軌道未執行。

---

## 陸、後續研究

1. **校準 learning goal 門檻。** (a)於 warmup 結束後才啟動 ε 排程;(b)以過去 N 步自然漂移之分位數(如 95 百分位)設定 ε;(c)以「違反比例 ≤ τ」取代「零違反」作為 Structuring 終止與 Network-Tuning 啟動條件。此為最直接檢驗第肆節第三小節機制之實驗:若機制成立,E2 之迴圈應消失,且 Structuring 僅於真實之容量不足時觸發。
2. **依原式實作 Structuring。** 以式 16–19 之原形式(gate 與 up 皆為 γ、殘差 / ζ、Node-Adding 後執行有限次 Weight-Tuning)重做 E2,並加入新增通道之增益上限,以分離「觸發條件」與「實作細節」對迴圈之貢獻。
3. **固定參考之再定義。** 以基底輸出為參考、搭配隨訓練放寬之容許帶,使 learning goal 回到「與目標表示之距離」之原意,並比較其與移動參考之差異。
4. **統計穩健性。** 至少三個種子;外部評估保存逐題結果,以配對 bootstrap(困惑度)與精確 McNemar 檢定(問答)報告顯著性。
5. **專家評估與一般能力。** 執行已備妥之金融專業人士盲評;加入一般繁中與英文基準,評估遺忘程度;以非模板之英文留出集取代 EDGAR 10-K。
6. **劑量與範圍。** 擴充高品質語料至 1.0 D* 以上;比較單層與多層(或 LoRA)設定下之劑量反應,檢驗「單層 FPT 之有效劑量遠低於 Chinchilla 比例」是否普遍成立。
7. **分散式軌道。** 於 AI-Stack(AMD MI300)軌道重現,檢驗結論與硬體無關,並將方法移回 12B 模型。

---

## 柒、結論

本研究將學習目標導向結構調控再預訓練演算法(LGDSRFPA)由 Gemma 3-TAIDE-LX-12B 移植至 Gemma-4-E4B,僅開放最後一層 Gated FFN,並以 0.82B tokens 之繁體中文金融語料於單台工作站完成 E1–E5 之完整實驗。主要發現有三:第一,於本設定下,僅 Weight-Tuning 之基準為最佳,於 0.258 D* 早停並為唯一降低繁中困惑度之模型(−4.1%);加入 Structuring 或完整演算法使驗證損失與困惑度劣化。第二,失效之機制可被精確定位:ε 於 warmup 前收斂至下限,warmup 暫態使 Structuring 自第 71 步起被觸發,新增之高增益通道放大漂移,形成無法自行終止之迴圈,並使以零違反為前提之 Network-Tuning 無從啟動。第三,單層 FPT 之劑量效益集中於前約 0.1 D*,遠低於 Chinchilla 比例所定之上限。

此等結果並不否定以可接受性準則調控結構之構想,而是界定其成立條件:控制門檻須相對於優化之自然動態校準,結構擴展須能區分「容量不足」與「優化暫態」,精簡機制須具備不依賴零違反之啟動條件。本研究所提供之受控證據、失效機制與可檢驗之修正方向,可作為此類閉環再預訓練方法後續發展之基礎。

---

## 聲明

**資料與程式可得性**:訓練與分析程式、設定檔、逐步訓練紀錄(metrics.jsonl)、結果表與圖已公開於 〔GitHub 儲存庫連結〕。年報與新聞原文受來源授權限制,不隨附;檢查點檔案可依合理要求提供。

**利益衝突**:〔待填〕

**經費**:〔待填〕

**生成式 AI 使用聲明**:〔依期刊規定填寫〕

---

## 參考文獻

Ashkboos, S., Croci, M. L., do Nascimento, M. G., Hoefler, T., & Hensman, J. (2024). SliceGPT: Compress large language models by deleting rows and columns. *International Conference on Learning Representations*.

Brown, T., Mann, B., Ryder, N., Subbiah, M., Kaplan, J. D., Dhariwal, P., et al. (2020). Language models are few-shot learners. *Advances in Neural Information Processing Systems, 33*, 1877–1901.

Chen, T., Goodfellow, I., & Shlens, J. (2016). Net2Net: Accelerating learning via knowledge transfer. *International Conference on Learning Representations*.

Dai, D., Dong, L., Hao, Y., Sui, Z., Chang, B., & Wei, F. (2022). Knowledge neurons in pretrained transformers. *Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics*, 8493–8502.

Evci, U., van Merriënboer, B., Unterthiner, T., Vladymyrov, M., & Pedregosa, F. (2022). GradMax: Growing neural networks using gradient information. *International Conference on Learning Representations*.

Fahlman, S. E., & Lebiere, C. (1990). The cascade-correlation learning architecture. *Advances in Neural Information Processing Systems, 2*, 524–532.

Frantar, E., & Alistarh, D. (2023). SparseGPT: Massive language models can be accurately pruned in one-shot. *Proceedings of the 40th International Conference on Machine Learning*, 10323–10337.

Geva, M., Schuster, R., Berant, J., & Levy, O. (2021). Transformer feed-forward layers are key-value memories. *Proceedings of the 2021 Conference on Empirical Methods in Natural Language Processing*, 5484–5495.

Google DeepMind. (2026). *Gemma 4 model card*. 〔待核:正式技術報告或模型卡網址〕

Gupta, K., Thérien, B., Ibrahim, A., Richter, M. L., Anthony, Q., Belilovsky, E., Rish, I., & Lesort, T. (2023). Continual pre-training of large language models: How to (re)warm your model? *arXiv preprint arXiv:2308.04014*.

Gururangan, S., Marasović, A., Swayamdipta, S., Lo, K., Beltagy, I., Downey, D., & Smith, N. A. (2020). Don't stop pretraining: Adapt language models to domains and tasks. *Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics*, 8342–8360.

Han, S., Pool, J., Tran, J., & Dally, W. (2015). Learning both weights and connections for efficient neural networks. *Advances in Neural Information Processing Systems, 28*.

Hoffmann, J., Borgeaud, S., Mensch, A., Buchatskaya, E., Cai, T., Rutherford, E., et al. (2022). Training compute-optimal large language models. *Advances in Neural Information Processing Systems, 35*.

Houlsby, N., Giurgiu, A., Jastrzebski, S., Morrone, B., De Laroussilhe, Q., Gesmundo, A., Attariyan, M., & Gelly, S. (2019). Parameter-efficient transfer learning for NLP. *Proceedings of the 36th International Conference on Machine Learning*, 2790–2799.

Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2022). LoRA: Low-rank adaptation of large language models. *International Conference on Learning Representations*.

Ibrahim, A., Thérien, B., Gupta, K., Richter, M. L., Anthony, Q., Lesort, T., Belilovsky, E., & Rish, I. (2024). Simple and scalable strategies to continually pre-train large language models. *Transactions on Machine Learning Research*.

Jadouli, A., & El Amrani, C. (2025). Deep learning with pretrained "internal world" layers: A Gemma 3-based modular architecture for wildfire prediction. *arXiv preprint arXiv:2504.18562*.

Kaplan, J., McCandlish, S., Henighan, T., Brown, T. B., Chess, B., Child, R., Gray, S., Radford, A., Wu, J., & Amodei, D. (2020). Scaling laws for neural language models. *arXiv preprint arXiv:2001.08361*.

Kirkpatrick, J., Pascanu, R., Rabinowitz, N., Veness, J., Desjardins, G., Rusu, A. A., et al. (2017). Overcoming catastrophic forgetting in neural networks. *Proceedings of the National Academy of Sciences, 114*(13), 3521–3526.

Lu, K., Grover, A., Abbeel, P., & Mordatch, I. (2022). Frozen pretrained transformers as universal computation engines. *Proceedings of the AAAI Conference on Artificial Intelligence, 36*(7), 7628–7636.

Luo, Y., Yang, Z., Meng, F., Li, Y., Zhou, J., & Zhang, Y. (2023). An empirical study of catastrophic forgetting in large language models during continual fine-tuning. *arXiv preprint arXiv:2308.08747*.

Ma, X., Fang, G., & Wang, X. (2023). LLM-Pruner: On the structural pruning of large language models. *Advances in Neural Information Processing Systems, 36*.

Meng, K., Bau, D., Andonian, A., & Belinkov, Y. (2022). Locating and editing factual associations in GPT. *Advances in Neural Information Processing Systems, 35*, 17359–17372.

Narayanan, D., Shoeybi, M., Casper, J., LeGresley, P., Patwary, M., Korthikanti, V., et al. (2021). Efficient large-scale language model training on GPU clusters using Megatron-LM. *Proceedings of the International Conference for High Performance Computing, Networking, Storage and Analysis*.

Ouyang, L., Wu, J., Jiang, X., Almeida, D., Wainwright, C., Mishkin, P., et al. (2022). Training language models to follow instructions with human feedback. *Advances in Neural Information Processing Systems, 35*, 27730–27744.

Pang, Z., Xie, Z., Man, Y., & Wang, Y.-X. (2023). Frozen transformers in language models are effective visual encoder layers. *arXiv preprint arXiv:2310.12973*.

Platt, J. (1991). A resource-allocating network for function interpolation. *Neural Computation, 3*(2), 213–225.

Rogers, A., Kovaleva, O., & Rumshisky, A. (2020). A primer in BERTology: What we know about how BERT works. *Transactions of the Association for Computational Linguistics, 8*, 842–866.

Shazeer, N. (2020). GLU variants improve transformer. *arXiv preprint arXiv:2002.05202*.

Tenney, I., Das, D., & Pavlick, E. (2019). BERT rediscovers the classical NLP pipeline. *Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics*, 4593–4601.

Touvron, H., Lavril, T., Izacard, G., Martinet, X., Lachaux, M.-A., Lacroix, T., et al. (2023). LLaMA: Open and efficient foundation language models. *arXiv preprint arXiv:2302.13971*.

Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention is all you need. *Advances in Neural Information Processing Systems, 30*.

Wallat, J., Singh, J., & Anand, A. (2020). BERTnesia: Investigating the capture and forgetting of knowledge in BERT. *Proceedings of the Third BlackboxNLP Workshop on Analyzing and Interpreting Neural Networks for NLP*, 174–183.

Wu, S., Irsoy, O., Lu, S., Dabravolski, V., Dredze, M., Gehrmann, S., Kambadur, P., Rosenberg, D., & Mann, G. (2023). BloombergGPT: A large language model for finance. *arXiv preprint arXiv:2303.17564*.

Yang, H., Liu, X.-Y., & Wang, C. D. (2023). FinGPT: Open-source financial large language models. *arXiv preprint arXiv:2306.06031*.

〔待補:指導教授團隊之 learning goal / cramming / reorganizing 相關文獻〕

---

## 圖

**圖 1　LGDSRFPA 流程**(沿用原論文圖 3-1,將「第 48 層」改為「第 42 層」、d = 2,560、p₀ = 10,240)

**圖 2　結構動態**:(a)中介通道數 p;(b)參考集可接受率;(c)梯度範數(25 步中位數,對數);(d)每步表示漂移(對數,虛線為 ε 下限)。直線標示 E3 之資料切換(第 1,200、1,600 步)。檔案:`figures/fig2_structure_dynamics.png`

**圖 3　語料劑量反應**:(左)v3 驗證損失對劑量;(右)每次評估之 |ΔL_val|(對數),虛線為早停門檻。檔案:`figures/fig3_dose_response.png`

---

## 附錄 A　完整超參數

| 類別 | 參數 | 值 |
|---|---|---|
| 模型 | 可訓練範圍 | 第 42 層 Gated FFN(+ gate/up bias 2p) |
| 資料 | 序列長度 / 每步 tokens | 4,096 / 262,144(4 × 16 累積) |
| | L_val 集 / 參考集 R | 128 / 64 條序列(不重疊) |
| 優化 | AdamW β / weight decay | (0.9, 0.95) / 0 |
| | 學習率 / warmup / 最低 | 2e-5 / 100 步 / 1e-6(cosine) |
| | 梯度裁切 / 精度 / 種子 | 1.0 / bf16 / 42 |
| Learning goal | ε₀ / 下限 / 遞減 | 0.015 / 0.005 / ×0.95(無違反時) |
| | 參考 / 檢核頻率 | 移動參考 / 每步 |
| Structuring | 隔離最大嘗試 T / 每步最多新增 | 32 / 8 |
| | 修復目標 / gate 增益 | 殘差 ≤ 0.5ε / β = 4/ζ |
| Network-Tuning | 頻率 / 剪枝單位 / F_max | 每 25 步 / 32 通道 / 5 |
| | λ₀ / 範圍 / η / γ | 1e-6 / [1e-8, 1e-4] / 1.05 / 0.70 |
| 停止 | 評估頻率 / 平穩門檻 / 連續次數 | 25 步 / 1e-3 / 3(第 100 步後) |
| | 上限 / 安全停止 | D* = 1.573B tokens / NaN 或損失 > 5 × 最佳 |
| 硬體 | 平台 / 軟體 | ASUS Ascent GX10(GB10,128 GB)/ PyTorch 2.11 + transformers 5.8 |

## 附錄 B　等步數比較(E1 與 E2,節錄)

| 步數 | L_val E1 | L_val E2 | 可接受率 E1 | 可接受率 E2 | p E2 | 梯度範數 E1 | 梯度範數 E2 |
|---|---|---|---|---|---|---|---|
| 100 | 3.372 | 3.389 | 0.000 | 0.250 | 10,467 | 1.63 | 3.42 |
| 300 | 2.875 | 2.852 | 1.000 | 0.219 | 12,067 | 0.27 | 1.80 |
| 600 | 2.687 | 2.724 | 1.000 | 0.047 | 14,378 | 0.30 | 5.94 |
| 900 | 2.612 | 2.682 | 1.000 | 0.094 | 16,324 | 0.30 | 12.94 |
| 1,200 | 2.580 | 2.653 | 1.000 | 0.062 | 18,047 | 0.32 | 11.88 |
| 1,500 | 2.564 | 2.633 | 1.000 | 0.109 | 19,625 | 0.32 | 17.50 |
| 1,550 | 2.563 | 2.645 | 1.000 | 0.078 | 19,871 | 0.38 | 11.81 |
