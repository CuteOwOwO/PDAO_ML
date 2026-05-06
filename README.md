# PDAO 2025 — 廣告效果預測系統

## 題目簡介

預測 Facebook 廣告投放的三個目標值（三目標同時回歸）：

| 目標 | 定義 | 特性 |
|------|------|------|
| **cost** | 廣告總花費 | 長尾分布，極值多 |
| **CTR** | Clicks / Impressions | 0~1 之間，高度偏斜 |
| **CPC** | cost / Clicks | 同樣長尾 |

所有目標值皆先做 `log(1+y)` 轉換後訓練，預測完再以 `expm1` 反轉回原始尺度。

---

## 執行方式

```bash
cd /work/u4161854/pdao2025

python step1new.py      # 特徵工程 + 儲存 mapping
python step2eemble.py   # 訓練 9 個模型 + Ridge stacking
python step3.py         # 預測 50 份測資 + 打包 submit.py
```

---

## 程式架構

```
pdao2025/
├── step1new.py           # 資料載入、特徵工程、Train/Val 切分
├── step2eemble.py        # 三模型訓練 × 三目標 + Ridge meta-learner
├── step3.py              # 測試集推論 + 打包輸出
├── models_ensemble/
│   ├── xgb_{cost,ctr,cpc}.json     # XGBoost 模型
│   ├── lgb_{cost,ctr,cpc}.txt      # LightGBM 模型
│   ├── cat_{cost,ctr,cpc}.cbm      # CatBoost 模型
│   ├── ridge_{cost,ctr,cpc}.pkl    # Ridge meta-learner (stacking)
│   ├── cat_mapping.json            # 類別特徵字典
│   ├── te_mapping.json             # Target Encoding 查詢表
│   ├── roll_mapping.json           # Rolling/Lag 歷史均值查詢表
│   └── ensemble_weights.json       # SLSQP 最佳化集成權重 (fallback)
└── ML_TEST/
    ├── data_24_25.csv              # 訓練資料（2024~2025）
    ├── public/testcase{1..50}.csv  # 50 份測試案例
    ├── prediction/{1..50}.out      # 預測輸出
    └── submit.py                   # 最終提交
```

---

## 使用的 ML 技術總覽

| 技術 | 類別 | 用途 |
|------|------|------|
| **Gradient Boosted Trees (GBDT)** | 監督式學習 | 主要預測模型骨幹（XGBoost / LightGBM / CatBoost） |
| **Heterogeneous Ensemble** | 集成學習 | 結合三種不同 GBDT 實作，降低 variance |
| **Ridge Meta-Learner (Stacking)** | 集成學習 | 第二層學習最佳線性組合，比固定權重更彈性 |
| **SLSQP Constrained Optimization** | 集成學習 | 在 simplex 可行域內搜索最佳集成權重（fallback） |
| **Bayesian Smoothed OOF Target Encoding** | 特徵工程 | 對類別欄位做 5-Fold OOF TE + 貝葉斯平滑，防 leakage |
| **Cyclical Feature Encoding** | 特徵工程 | sin/cos 轉換月份、星期，正確表達週期距離 |
| **Temporal Rolling EMA** | 特徵工程 | shift(1)+EMA(span=7)，捕捉近期趨勢且防洩漏 |
| **Lag Features** | 特徵工程 | lag-1 / lag-7 捕捉直接時序依賴 |
| **Funnel Ratio Features** | 領域知識 | 行銷漏斗各階段轉換率 |
| **Exponential Decay Sample Weight** | 訓練策略 | 近期樣本權重更高，對抗 concept drift |
| **Log-Target Transformation** | 目標處理 | 壓縮長尾分布，穩定梯度 |
| **Temporal Train/Val Split** | 模型評估 | 時序切分，防止時序洩漏 |
| **Early Stopping** | 正則化 | 監控 Val RMSE，防過擬合 |
| **GPU Acceleration** | 工程優化 | XGBoost cuda + CatBoost GPU |

---

## 技術細節與選擇理由

### 1. Log-Target Transformation

**做了什麼：** 訓練前 `y' = log(1+y)`，預測後 `expm1` 反轉。

**選擇理由：**
- cost / CPC 分布嚴重右偏，少數高值樣本主導 RMSE 梯度
- log 轉換後趨近常態，梯度更均勻，GBDT 分裂增益更穩定
- 同時確保預測值反轉後永遠非負

---

### 2. Temporal Train/Val Split

**做了什麼：** `2025-11-01` 之前為訓練集，之後為驗證集。

**選擇理由：**
- 廣告效果有時間相依性（季節、演算法更新）
- 隨機切分讓模型「看到未來」，驗證分數虛高
- 時序切分模擬真實推論場景，評估更可信

---

### 3. Heterogeneous GBDT Ensemble（異質集成）

對每個目標各訓練三模型，共 9 個：

| 模型 | 關鍵設定 | 核心差異 |
|------|----------|----------|
| **XGBoost** | `device=cuda, max_depth=7, lr=0.04` | Level-wise 分裂，L1/L2 正則化 |
| **LightGBM** | `num_leaves=31, min_child_samples=50` | Leaf-wise 分裂，速度更快 |
| **CatBoost** | `depth=6, task_type=GPU` | Ordered Boosting，類別特徵天然支援 |

**選擇理由：** 三者雖同屬 GBDT，內部分裂策略、正則化、類別特徵處理各不同，預測誤差方向不完全一致，集成後可互相抵銷偏差，Bias-Variance Tradeoff 更優。

---

### 4. Exponential Decay 樣本時序加權

$$w_i = \exp\!\left(-\frac{\Delta t_i}{90}\right)$$

其中 $\Delta t_i$ 為距訓練集最後一天的天數，半衰期 90 天。

**選擇理由：** 廣告市場存在 concept drift（偏好、競爭環境隨時間漂移），舊資料若與近期分布差距過大反而引入偏差。指數衰減平衡歷史資訊量與近期代表性。

---

### 5. Cyclical Encoding

$$\text{Month\_sin} = \sin\!\left(\frac{2\pi \cdot \text{Month}}{12}\right)$$

**選擇理由：** 整數編碼的月份讓模型認為 12月 與 1月 距離為 11，sin/cos 編碼使相鄰月份在特徵空間中真正相鄰。

---

### 6. Temporal Rolling EMA

```python
x.shift(1).ewm(span=7, min_periods=1).mean()
```

按 Placement / publisher_platform / optimization_goal 分組，產生 5 個 rolling 特徵。

**選擇理由（EMA 取代 SMA）：** 廣告效果衰減快，近期訊號更重要；EMA 給昨天最高權重，7天前約降為昨天的 1/3。

**選擇理由（群組鍵）：** Account_ID / Campaign_ID / Ad_ID 在此資料集 `nunique=1`（全為 Mock 值），必須改用有真實變異的欄位（Placement=58種 等）才有辨識力。

---

### 7. Lag 特徵

```python
df.groupby(entity)[metric].transform(lambda x: x.shift(lag))
```

lag-1（昨天）與 lag-7（上週同天），共 8 個特徵。

**選擇理由：** Rolling EMA 是平滑趨勢，無法表達「昨天突發爆量」；lag 特徵讓模型直接學習前一天的因果依賴。

---

### 8. Bayesian Smoothed OOF Target Encoding

5-Fold OOF 編碼搭配貝葉斯平滑：

$$\hat{y}_{g} = \frac{n_g \cdot \bar{y}_g + k \cdot \bar{y}_{global}}{n_g + k}, \quad k=15$$

對 Placement、publisher_platform、optimization_goal、Device_platform × 三個目標 = 12 個 TE 特徵。

**選擇理由（OOF）：** 避免 target leakage，每筆樣本的 TE 值由「看不到自己的」fold 計算。

**選擇理由（貝葉斯平滑）：** 稀有類別只有 1~2 筆時直接取均值等於用噪聲當特徵；$k=15$ 讓稀有類別靠近全局均值，降低過擬合。

---

### 9. SLSQP 約束最佳化集成權重

$$\min_{w} \text{RMSE}(w_1\hat{y}_{XGB}+w_2\hat{y}_{LGB}+w_3\hat{y}_{CAT},\, y_{val}), \quad w_i \geq 0,\; \sum w_i = 1$$

5 個不同起始點多重啟動，最終權重：

| 目標 | XGB | LGB | CAT |
|------|-----|-----|-----|
| cost | 0.446 | 0.460 | 0.094 |
| CTR  | 0.673 | 0.117 | 0.209 |
| CPC  | 0.621 | 0.248 | 0.132 |

**選擇理由（SLSQP 取代 Nelder-Mead）：** Nelder-Mead 是無約束優化器，需事後 abs/normalize，搜尋空間與目標空間不一致。SLSQP 直接在 simplex 可行域內搜索，保證解永遠合法。

---

### 10. Ridge Meta-Learner（Stacking）

$$\hat{y}_{stack} = \beta_0 + \beta_1 \hat{y}_{XGB} + \beta_2 \hat{y}_{LGB} + \beta_3 \hat{y}_{CAT}$$

特徵先 StandardScaler 標準化，`alpha=1.0` L2 正則化。推論時優先使用 Ridge，fallback 到 SLSQP 權重。

**選擇理由（優於固定權重）：** SLSQP 假設三模型的貢獻比例與輸入無關；Ridge 可透過截距項學到整體預測偏差，並學到更彈性的線性組合。

**選擇理由（用 Ridge 不用 OLS）：** 三個模型預測值高度相關，OLS 在多重共線性下係數不穩定；L2 正則化讓係數保持合理範圍。

---

## 完整特徵清單

| 類別 | 特徵名稱 |
|------|----------|
| 時間（循環編碼） | `Month_sin`, `Month_cos`, `DayOfWeek_sin`, `DayOfWeek_cos` |
| 時間（細粒度） | `Month`, `DayOfWeek`, `WeekOfYear`, `DayOfYear`, `Quarter`, `IsWeekend` |
| 漏斗轉換率 | `Funnel_View_to_Cart`, `Funnel_Cart_to_Purchase`, `Engagement_Rate` |
| 交叉特徵 | `Cross_Placement_Device` |
| Rolling EMA（7天） | `Plac_Reach_r7`, `Plac_Engage_r7`, `Pub_Reach_r7`, `Pub_Engage_r7`, `Goal_Purchase_r7` |
| Lag（昨天/上週） | `Plac_Reach_lag1/7`, `Plac_Engage_lag1/7`, `Pub_Reach_lag1/7`, `Goal_Purchase_lag1/7` |
| Target Encoding | `Placement_TE_{cost,CTR,CPC}`, `publisher_platform_TE_{...}`, `optimization_goal_TE_{...}`, `Device_platform_TE_{...}` |
| 原始類別欄位 | `Placement`, `Device_platform`, `publisher_platform`, `optimization_goal`, ... |
