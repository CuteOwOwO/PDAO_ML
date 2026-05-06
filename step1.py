import polars as pl
import numpy as np
from pathlib import Path

DATA_PATH = Path("ML_TEST/data_24_25.csv")

def load_and_prepare_data(file_path):
    print(f"📥 正在用 Polars 高速載入資料: {file_path} ...")
    df = pl.read_csv(file_path)
    
    # 1. 處理時間特徵 (轉換為 datetime)
    df = df.with_columns(
        pl.col("Date").str.strptime(pl.Date, "%Y-%m-%d") 
    )
    
    # ==========================================
    # 🌟 新增：進階特徵工程 (Feature Engineering)
    # ==========================================
    print("🛠️ 正在構建進階特徵 (漏斗轉換率、互動率、交叉特徵)...")
    df = df.with_columns([
        # 漏斗 1：觀看內容 -> 加入購物車的轉換率
        pl.when(pl.col("ViewContent") == 0).then(0.0)
          .otherwise(pl.col("AddToCart") / pl.col("ViewContent")).alias("Funnel_View_to_Cart"),
          
        # 漏斗 2：加入購物車 -> 購買的轉換率
        pl.when(pl.col("AddToCart") == 0).then(0.0)
          .otherwise(pl.col("Purchase") / pl.col("AddToCart")).alias("Funnel_Cart_to_Purchase"),
          
        # 互動率：總按讚留言數 / 觸及人數
        pl.when(pl.col("Reach") == 0).then(0.0)
          .otherwise((pl.col("Post_engagements") + pl.col("Post_reactions") + pl.col("Post_comments")) / pl.col("Reach")).alias("Engagement_Rate"),
          
        # 交叉特徵：版位與裝置平台結合 (例如: "Instagram_iOS")
        (pl.col("Placement").cast(pl.Utf8) + "_" + pl.col("Device_platform").cast(pl.Utf8)).alias("Cross_Placement_Device")
    ])
    # ==========================================

    print("⚙️ 正在計算 Target 並進行 log(1+x) 轉換...")
    # 2. 計算 Target (CTR 與 CPC)
    df = df.with_columns([
        pl.when(pl.col("Impressions") == 0).then(0.0)
          .otherwise(pl.col("Clicks_all") / pl.col("Impressions")).alias("CTR"),
        pl.when(pl.col("Clicks_all") == 0).then(0.0)
          .otherwise(pl.col("cost") / pl.col("Clicks_all")).alias("CPC")
    ])
    
    # 3. Log 轉換
    df = df.with_columns([
        pl.col("cost").log1p().alias("target_cost_log"),
        pl.col("CTR").log1p().alias("target_CTR_log"),
        pl.col("CPC").log1p().alias("target_CPC_log")
    ])
    
    # 4. Train / Val 切分
    split_date = pl.date(2025, 11, 1)
    train_df = df.filter(pl.col("Date") < split_date)
    val_df = df.filter(pl.col("Date") >= split_date)
    
    print(f"📊 訓練集 (Train) 大小: {train_df.height} 筆")
    print(f"📊 驗證集 (Validation) 大小: {val_df.height} 筆")
    
    # 5. 拔除作弊欄位 (Drop Leakage Features)
    leakage_cols = ["cost", "Impressions", "Frequency", "Clicks_all", "CTR", "CPC"] 
    feature_cols = [c for c in train_df.columns if c not in leakage_cols and not c.startswith("target_")]
    
    X_train = train_df.select(feature_cols).to_pandas()
    y_train_cost = train_df.select("target_cost_log").to_series().to_numpy()
    y_train_ctr = train_df.select("target_CTR_log").to_series().to_numpy()
    y_train_cpc = train_df.select("target_CPC_log").to_series().to_numpy()
    
    X_val = val_df.select(feature_cols).to_pandas()
    y_val_cost = val_df.select("target_cost_log").to_series().to_numpy()
    y_val_ctr = val_df.select("target_CTR_log").to_series().to_numpy()
    y_val_cpc = val_df.select("target_CPC_log").to_series().to_numpy()
    
    print("✅ 資料前處理與特徵工程完成！")
    return X_train, y_train_cost, y_train_ctr, y_train_cpc, X_val, y_val_cost, y_val_ctr, y_val_cpc

if __name__ == "__main__":
    X_train, y_train_cost, y_train_ctr, y_train_cpc, X_val, y_val_cost, y_val_ctr, y_val_cpc = load_and_prepare_data(DATA_PATH)