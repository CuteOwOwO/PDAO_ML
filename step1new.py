import polars as pl
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
import json
import os
from pathlib import Path

DATA_PATH = Path("ML_TEST/data_24_25.csv")

def _rolling_transform(x):
    """Per-group shift(1) + EMA(span=7)，越近越重要且防止洩漏。"""
    return x.shift(1).ewm(span=7, min_periods=1).mean()

def load_and_prepare_data(file_path):
    print(f"📥 正在用 Polars 高速載入資料: {file_path} ...")
    df = pl.read_csv(file_path)
    
    # 1. 處理時間與基礎特徵
    df = df.with_columns(pl.col("Date").str.strptime(pl.Date, "%Y-%m-%d"))
    
    df = df.with_columns([
        pl.when(pl.col("ViewContent") == 0).then(0.0).otherwise(pl.col("AddToCart") / pl.col("ViewContent")).alias("Funnel_View_to_Cart"),
        pl.when(pl.col("AddToCart") == 0).then(0.0).otherwise(pl.col("Purchase") / pl.col("AddToCart")).alias("Funnel_Cart_to_Purchase"),
        pl.when(pl.col("Reach") == 0).then(0.0).otherwise((pl.col("Post_engagements") + pl.col("Post_reactions") + pl.col("Post_comments")) / pl.col("Reach")).alias("Engagement_Rate"),
        (pl.col("Placement").cast(pl.Utf8) + "_" + pl.col("Device_platform").cast(pl.Utf8)).alias("Cross_Placement_Device")
    ])

    # 1b. 🌟 新增：循環日期特徵 (Cyclical Encoding)
    _PI = 3.14159265358979
    df = df.with_columns([
        pl.col("Date").dt.week().alias("WeekOfYear"),
        pl.col("Date").dt.ordinal_day().alias("DayOfYear"),
        (pl.col("Date").dt.weekday() >= 5).cast(pl.Int32).alias("IsWeekend"),
        pl.col("Date").dt.quarter().alias("Quarter"),
        (pl.col("Date").dt.month().cast(pl.Float64) * (2 * _PI / 12)).sin().alias("Month_sin"),
        (pl.col("Date").dt.month().cast(pl.Float64) * (2 * _PI / 12)).cos().alias("Month_cos"),
        (pl.col("Date").dt.weekday().cast(pl.Float64) * (2 * _PI / 7)).sin().alias("DayOfWeek_sin"),
        (pl.col("Date").dt.weekday().cast(pl.Float64) * (2 * _PI / 7)).cos().alias("DayOfWeek_cos"),
    ])
    
    # 2. 計算 Target 與對數轉換
    df = df.with_columns([
        pl.when(pl.col("Impressions") == 0).then(0.0).otherwise(pl.col("Clicks_all") / pl.col("Impressions")).alias("CTR"),
        pl.when(pl.col("Clicks_all") == 0).then(0.0).otherwise(pl.col("cost") / pl.col("Clicks_all")).alias("CPC")
    ])
    df = df.with_columns([
        pl.col("cost").log1p().alias("target_cost_log"),
        pl.col("CTR").log1p().alias("target_CTR_log"),
        pl.col("CPC").log1p().alias("target_CPC_log")
    ])
    
    # 3. 🌟 新增：時序滾動視窗特徵 (Rolling Window Features)
    #    先轉成 Pandas 整體排序後計算，再按日期切分，確保 val 能利用 train 歷史
    print("📈 正在計算時序滾動特徵 (7-day rolling per entity)...")
    df_pandas = df.to_pandas()
    df_pandas["Date"] = pd.to_datetime(df_pandas["Date"])
    df_pandas = df_pandas.sort_values("Date").reset_index(drop=True)

    # 按 entity 分組計算 rolling，shift(1) 避免洩漏
    # ⚠️ 改用有辨識力的欄位 (Account/Campaign/Ad ID 在此資料集 nunique=1 無用)
    _roll_specs = [
        ("Placement",          "Reach",            "Plac_Reach_r7"),
        ("Placement",          "Post_engagements", "Plac_Engage_r7"),
        ("publisher_platform", "Reach",            "Pub_Reach_r7"),
        ("publisher_platform", "Post_engagements", "Pub_Engage_r7"),
        ("optimization_goal",  "Purchase",         "Goal_Purchase_r7"),
    ]
    for entity, metric, col_name in _roll_specs:
        df_pandas[col_name] = (
            df_pandas.groupby(entity)[metric]
            .transform(_rolling_transform)
            .fillna(df_pandas[metric].mean())
        )

    # 🌟 新增：Lag 特徵 (lag_1=昨天, lag_7=上週同天)
    print("📅 正在計算 Lag 特徵 (lag-1 / lag-7)...")
    _lag_specs = [
        ("Placement",          "Reach",            "Plac_Reach_lag1",    1),
        ("Placement",          "Reach",            "Plac_Reach_lag7",    7),
        ("Placement",          "Post_engagements", "Plac_Engage_lag1",   1),
        ("Placement",          "Post_engagements", "Plac_Engage_lag7",   7),
        ("publisher_platform", "Reach",            "Pub_Reach_lag1",     1),
        ("publisher_platform", "Reach",            "Pub_Reach_lag7",     7),
        ("optimization_goal",  "Purchase",         "Goal_Purchase_lag1", 1),
        ("optimization_goal",  "Purchase",         "Goal_Purchase_lag7", 7),
    ]
    for entity, metric, col_name, lag in _lag_specs:
        df_pandas[col_name] = (
            df_pandas.groupby(entity)[metric]
            .transform(lambda x, l=lag: x.shift(l))
            .fillna(df_pandas[metric].mean())
        )

    # 4. Train/Val 切分
    split_date = pd.Timestamp("2025-11-01")
    train_df = df_pandas[df_pandas["Date"] < split_date].reset_index(drop=True)
    val_df   = df_pandas[df_pandas["Date"] >= split_date].reset_index(drop=True)
    
    # ==========================================
    # 🌟 啟動大絕招：K-Fold Target Encoding
    # ==========================================
    print("🪄 正在發動大絕招：5-Fold 歷史績效編碼 (Target Encoding)...")
    # ⚠️ 改用有變異的欄位 (Account/Campaign/Ad ID 在此資料集 nunique=1)
    te_cols = ['Placement', 'publisher_platform', 'optimization_goal', 'Device_platform']
    target_cols = ['target_cost_log', 'target_CTR_log', 'target_CPC_log']
    
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    te_mapping = {col: {t: {} for t in target_cols} for col in te_cols}
    
    for col in te_cols:
        for target in target_cols:
            new_col_name = f"{col}_TE_{target}"
            train_df[new_col_name] = np.nan
            global_mean = train_df[target].mean()
            _TE_K = 15  # Bayesian 平滑因子：樣本數越少越靠近全局均值
            
            # Out-of-Fold 編碼 + Bayesian 平滑 (防作弊 + 稀有 ID 穩定化)
            for train_idx, valid_idx in kf.split(train_df):
                fold_stats = train_df.iloc[train_idx].groupby(col)[target].agg(['mean', 'count'])
                smoothed = (fold_stats['count'] * fold_stats['mean'] + _TE_K * global_mean) / (fold_stats['count'] + _TE_K)
                train_df.loc[valid_idx, new_col_name] = train_df.loc[valid_idx, col].map(smoothed)
            
            train_df[new_col_name] = train_df[new_col_name].fillna(global_mean)
            
            # 結算整份 Train（含 Bayesian 平滑），留給 Val 和最終測試集使用
            full_stats = train_df.groupby(col)[target].agg(['mean', 'count'])
            smoothed_full = (full_stats['count'] * full_stats['mean'] + _TE_K * global_mean) / (full_stats['count'] + _TE_K)
            val_df[new_col_name] = val_df[col].map(smoothed_full).fillna(global_mean)
            
            # 存入字典備用
            te_mapping[col][target] = {str(k): float(v) for k, v in smoothed_full.items()}
            te_mapping[col][target]["_GLOBAL_MEAN_"] = global_mean
            
    # 將這本「歷史績效字典」存起來，考試時可以翻閱
    os.makedirs("models_ensemble", exist_ok=True)
    with open("ML_TEST/te_mapping.json", "w", encoding="utf-8") as f:
        json.dump(te_mapping, f, ensure_ascii=False)
    with open("models_ensemble/te_mapping.json", "w", encoding="utf-8") as f:
        json.dump(te_mapping, f, ensure_ascii=False)
    # ==========================================

    # 🌟 新增：儲存 rolling 特徵的 entity 平均值供測試集查詢
    print("💾 正在儲存 roll_mapping 供測試集推論使用...")
    roll_mapping = {}
    _entity_map = {
        "Plac_Reach_r7":   "Placement",
        "Plac_Engage_r7":  "Placement",
        "Pub_Reach_r7":    "publisher_platform",
        "Pub_Engage_r7":   "publisher_platform",
        "Goal_Purchase_r7":"optimization_goal",
    }
    for col_name, entity in _entity_map.items():
        global_mean = float(train_df[col_name].mean())
        entity_means = train_df.groupby(entity)[col_name].mean().to_dict()
        roll_mapping[col_name] = {
            "entity": entity,
            "values": {str(k): float(v) for k, v in entity_means.items()},
            "_GLOBAL_MEAN_": global_mean,
        }
    # 🌟 新增：lag 特徵也存入 roll_mapping（測試集用 entity 歷史均值代替）
    _lag_entity_map = {
        "Plac_Reach_lag1":    "Placement",
        "Plac_Reach_lag7":    "Placement",
        "Plac_Engage_lag1":   "Placement",
        "Plac_Engage_lag7":   "Placement",
        "Pub_Reach_lag1":     "publisher_platform",
        "Pub_Reach_lag7":     "publisher_platform",
        "Goal_Purchase_lag1": "optimization_goal",
        "Goal_Purchase_lag7": "optimization_goal",
    }
    for lag_col, lag_entity in _lag_entity_map.items():
        lag_global_mean = float(train_df[lag_col].mean())
        lag_entity_means = train_df.groupby(lag_entity)[lag_col].mean().to_dict()
        roll_mapping[lag_col] = {
            "entity": lag_entity,
            "values": {str(k): float(v) for k, v in lag_entity_means.items()},
            "_GLOBAL_MEAN_": lag_global_mean,
        }
    with open("models_ensemble/roll_mapping.json", "w", encoding="utf-8") as f:
        json.dump(roll_mapping, f, ensure_ascii=False)

    # 5. 拔除作弊欄位並輸出
    leakage_cols = ["cost", "Impressions", "Frequency", "Clicks_all", "CTR", "CPC"] 
    feature_cols = [c for c in train_df.columns if c not in leakage_cols and not c.startswith("target_")]
    
    X_train = train_df[feature_cols]
    y_train_cost = train_df["target_cost_log"].values
    y_train_ctr = train_df["target_CTR_log"].values
    y_train_cpc = train_df["target_CPC_log"].values
    
    X_val = val_df[feature_cols]
    y_val_cost = val_df["target_cost_log"].values
    y_val_ctr = val_df["target_CTR_log"].values
    y_val_cpc = val_df["target_CPC_log"].values
    
    print(f"📊 添加目標編碼後，特徵數量暴增為: {len(feature_cols)} 個！")
    print("✅ 終極資料前處理完成！")
    return X_train, y_train_cost, y_train_ctr, y_train_cpc, X_val, y_val_cost, y_val_ctr, y_val_cpc

if __name__ == "__main__":
    load_and_prepare_data(DATA_PATH)