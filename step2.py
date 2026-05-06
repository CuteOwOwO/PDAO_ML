import pandas as pd
import xgboost as xgb
import optuna
import json
import time
import os
from step1 import load_and_prepare_data, DATA_PATH

os.makedirs("models", exist_ok=True)

def preprocess_features(df):
    """處理時間特徵與轉換 Category"""
    if 'Date' in df.columns:
        df['Date'] = pd.to_datetime(df['Date'])
        df['Month'] = df['Date'].dt.month
        df['DayOfWeek'] = df['Date'].dt.dayofweek
        df = df.drop(columns=['Date'])
        
    if 'crawler_time' in df.columns:
        df = df.drop(columns=['crawler_time'])
        
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].fillna("UNKNOWN").astype(str).astype('category')
    return df

def tune_and_train_model(target_name, X_train, y_train, X_val, y_val, n_trials=30):
    print(f"\n🔍 開始使用 Optuna 爆搜 {target_name.upper()} 模型的最佳參數...")
    
    def objective(trial):
        # 讓 Optuna 嘗試的超參數範圍
        params = {
            "n_estimators": 500, # 搜參數時不用跑到 1500，節省時間
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
            "max_depth": trial.suggest_int("max_depth", 4, 10),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "tree_method": "hist",
            "device": "cuda",
            "enable_categorical": True,
            "eval_metric": "rmse",
            "early_stopping_rounds": 20,
            "random_state": 42
        }
        
        # 隱藏訓練日誌，只看最終分數
        model = xgb.XGBRegressor(**params)
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False
        )
        return model.best_score

    # 建立 Optuna 實驗 (目標是最小化 RMSE)
    study = optuna.create_study(direction="minimize", study_name=f"xgb_{target_name}")
    study.optimize(objective, n_trials=n_trials)
    
    print(f"🎯 {target_name.upper()} 最佳 RMSE: {study.best_value:.4f}")
    print(f"🔧 最佳參數: {study.best_params}")
    
    # 拿最好的參數，重新訓練一個滿血版 (n_estimators=1500) 的模型
    print(f"🚀 使用最佳參數訓練最終 {target_name.upper()} 模型...")
    best_params = study.best_params
    best_params.update({
        "n_estimators": 1500,
        "tree_method": "hist",
        "device": "cuda",
        "enable_categorical": True,
        "eval_metric": "rmse",
        "early_stopping_rounds": 50,
        "random_state": 42
    })
    
    final_model = xgb.XGBRegressor(**best_params)
    final_model.fit(
        X_train, y_train,
        eval_set=[(X_train, y_train), (X_val, y_val)],
        verbose=100
    )
    
    model_path = f"models/xgb_{target_name}.json"
    final_model.save_model(model_path)
    print(f"💾 {target_name.upper()} 模型已儲存！")
    return final_model

def main():
    X_train, y_train_cost, y_train_ctr, y_train_cpc, X_val, y_val_cost, y_val_ctr, y_val_cpc = load_and_prepare_data(DATA_PATH)
    
    print("\n⚙️ 正在處理特徵與建立類別字典...")
    X_train = preprocess_features(X_train)
    X_val = preprocess_features(X_val)
    
    # 儲存類別字典給 Step 3 測試集使用
    cat_mapping = {}
    for col in X_train.columns:
        if X_train[col].dtype.name == 'category':
            cat_mapping[col] = list(X_train[col].cat.categories)
            
    with open("models/cat_mapping.json", "w", encoding="utf-8") as f:
        json.dump(cat_mapping, f, ensure_ascii=False)
        
    # n_trials=20 代表每個目標跑 20 次實驗，如果你覺得國網跑很快，可以調高到 50
    model_cost = tune_and_train_model("cost", X_train, y_train_cost, X_val, y_val_cost, n_trials=20)
    model_ctr = tune_and_train_model("ctr", X_train, y_train_ctr, X_val, y_val_ctr, n_trials=20)
    model_cpc = tune_and_train_model("cpc", X_train, y_train_cpc, X_val, y_val_cpc, n_trials=20)
    
    print("\n🎉 進階模型全數訓練與封裝完畢！")

if __name__ == "__main__":
    main()