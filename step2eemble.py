import pandas as pd
import numpy as np
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRegressor
from scipy.optimize import minimize
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import pickle
import json
import os
import time
from step1new import load_and_prepare_data, DATA_PATH

os.makedirs("models_ensemble", exist_ok=True)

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

def train_three_models(target_name, X_train, y_train, X_val, y_val, sample_weight=None):
    print(f"\n🚀 正在集結 {target_name.upper()} 模型三劍客...")
    
    # 提取類別特徵名稱 (CatBoost 需要明確指定)
    cat_features = [col for col in X_train.columns if X_train[col].dtype.name == 'category']
    
    # --- 1. XGBoost (套用剛剛 Optuna 找出的最佳參數) ---
    print(f"⚔️ [1/3] 訓練 XGBoost...")
    xgb_model = xgb.XGBRegressor(
        n_estimators=1000, learning_rate=0.04, max_depth=7, subsample=0.75, colsample_bytree=0.9,
        tree_method="hist", device="cuda", enable_categorical=True, early_stopping_rounds=50, random_state=42
    )
    xgb_model.fit(X_train, y_train, sample_weight=sample_weight, eval_set=[(X_val, y_val)], verbose=False)
    xgb_model.save_model(f"models_ensemble/xgb_{target_name}.json")
    print(f"   XGBoost 最佳 RMSE: {xgb_model.best_score:.4f}")

    # --- 2. LightGBM ---
    print(f"⚔️ [2/3] 訓練 LightGBM...")
    print(f"⚔️ [2/3] 訓練 LightGBM...")
    lgb_model = lgb.LGBMRegressor(
        n_estimators=1000, 
        learning_rate=0.04, 
        max_depth=7, 
        num_leaves=31,            # 稍微調降，避免硬要切分
        min_child_samples=50,     # 增加葉子的最小樣本數，提升泛化能力
        n_jobs=-1, 
        random_state=42,
        verbose=-1                # 關鍵：關閉煩人的警告訊息
    )
    # LightGBM 原生支援 Pandas category
    lgb_model.fit(
        X_train, y_train,
        sample_weight=sample_weight,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)]
    )
    lgb_model.booster_.save_model(f"models_ensemble/lgb_{target_name}.txt")
    
    # --- 3. CatBoost (極度強大的類別處理器) ---
    print(f"⚔️ [3/3] 訓練 CatBoost...")
    cat_model = CatBoostRegressor(
        iterations=1000, learning_rate=0.05, depth=6, 
        cat_features=cat_features, task_type="GPU", random_seed=42, verbose=False
    )
    # 這裡必須將 category 型態轉回字串給 CatBoost 吃
    X_train_cat = X_train.copy()
    X_val_cat = X_val.copy()
    for col in cat_features:
        X_train_cat[col] = X_train_cat[col].astype(str)
        X_val_cat[col] = X_val_cat[col].astype(str)
        
    cat_model.fit(X_train_cat, y_train, sample_weight=sample_weight, eval_set=(X_val_cat, y_val), early_stopping_rounds=50)
    cat_model.save_model(f"models_ensemble/cat_{target_name}.cbm")
    print(f"   CatBoost 最佳 RMSE: {cat_model.get_best_score()['validation']['RMSE']:.4f}")

    print(f"✅ {target_name.upper()} 三大模型封裝完畢！")

def main():
    X_train, y_train_cost, y_train_ctr, y_train_cpc, X_val, y_val_cost, y_val_ctr, y_val_cpc = load_and_prepare_data(DATA_PATH)
    
    # 🌟 新增：Exponential Decay 時序樣本權重（必須在 Date 被 drop 前計算）
    print("⏱️ 正在計算時序樣本權重（近期資料權重更高，半衰期 90 天）...")
    _train_dates = pd.to_datetime(X_train['Date'])
    _max_date = _train_dates.max()
    _days_ago = (_max_date - _train_dates).dt.days.values.astype(float)
    sample_weight = np.exp(-_days_ago / 90.0)
    sample_weight = (sample_weight / sample_weight.mean()).astype(np.float32)
    
    print("\n⚙️ 正在處理特徵與建立類別字典...")
    X_train = preprocess_features(X_train)
    X_val = preprocess_features(X_val)
    
    # 儲存字典
    cat_mapping = {}
    for col in X_train.columns:
        if X_train[col].dtype.name == 'category':
            cat_mapping[col] = list(X_train[col].cat.categories)
    with open("models_ensemble/cat_mapping.json", "w", encoding="utf-8") as f:
        json.dump(cat_mapping, f, ensure_ascii=False)
        
    # 一次練出 3 個目標 x 3 個模型 = 9 個神經網路/樹模型
    train_three_models("cost", X_train, y_train_cost, X_val, y_val_cost, sample_weight)
    train_three_models("ctr", X_train, y_train_ctr, X_val, y_val_ctr, sample_weight)
    train_three_models("cpc", X_train, y_train_cpc, X_val, y_val_cpc, sample_weight)

    # ==========================================
    # 🌟 新增：用 scipy.optimize 求最佳集成權重
    # ==========================================
    print("\n🔍 正在這用 scipy.optimize 搜尋最佳集成權重...")
    cat_features = [col for col in X_train.columns if X_train[col].dtype.name == 'category']
    ensemble_weights = {}

    for target_name, y_val in [("cost", y_val_cost), ("ctr", y_val_ctr), ("cpc", y_val_cpc)]:
        xgb_m = xgb.XGBRegressor()
        xgb_m.load_model(f"models_ensemble/xgb_{target_name}.json")
        lgb_m = lgb.Booster(model_file=f"models_ensemble/lgb_{target_name}.txt")
        cat_m = CatBoostRegressor()
        cat_m.load_model(f"models_ensemble/cat_{target_name}.cbm")

        pred_xgb = xgb_m.predict(X_val)
        pred_lgb = lgb_m.predict(X_val)
        X_val_cat = X_val.copy()
        for col in cat_features:
            X_val_cat[col] = X_val_cat[col].astype(str)
        pred_cat = cat_m.predict(X_val_cat)
        preds = [pred_xgb, pred_lgb, pred_cat]

        # === Ridge Meta-Learner (Stacking) ===
        # 用 val 預測值當 Level-1 特徵，訓練 Ridge 學習最佳線性組合
        level1_val = np.column_stack([pred_xgb, pred_lgb, pred_cat])
        scaler = StandardScaler()
        level1_val_scaled = scaler.fit_transform(level1_val)
        ridge = Ridge(alpha=1.0, fit_intercept=True)
        ridge.fit(level1_val_scaled, y_val)
        ridge_meta = {'ridge': ridge, 'scaler': scaler}
        with open(f"models_ensemble/ridge_{target_name}.pkl", "wb") as f:
            pickle.dump(ridge_meta, f)
        ridge_pred = ridge.predict(level1_val_scaled)
        ridge_rmse = float(np.sqrt(np.mean((ridge_pred - y_val)**2)))
        print(f"   {target_name.upper():4s} Ridge  係數: XGB={ridge.coef_[0]:.3f} LGB={ridge.coef_[1]:.3f} CAT={ridge.coef_[2]:.3f} intercept={ridge.intercept_:.4f}  (Val RMSE={ridge_rmse:.4f})")
        # =====================================

        def objective(weights):
            ensemble = weights[0]*preds[0] + weights[1]*preds[1] + weights[2]*preds[2]
            return float(np.sqrt(np.mean((ensemble - y_val)**2)))

        # SLSQP：直接施加 w>=0, sum=1 硬約束，比 Nelder-Mead abs/normalize hack 更嚴謹
        constraints = [{'type': 'eq', 'fun': lambda w: w.sum() - 1.0}]
        bounds = [(0.0, 1.0)] * 3

        best_w, best_val = None, float('inf')
        for x0 in [[1/3,1/3,1/3],[0.5,0.3,0.2],[0.4,0.4,0.2],[0.6,0.2,0.2],[0.2,0.5,0.3]]:
            res = minimize(objective, x0, method='SLSQP',
                           bounds=bounds, constraints=constraints,
                           options={'maxiter': 5000, 'ftol': 1e-10})
            if res.fun < best_val:
                best_val = res.fun
                best_w = np.array(res.x)

        w = np.clip(best_w, 0, None)
        w = w / w.sum()
        ensemble_weights[target_name] = w.tolist()
        print(f"   {target_name.upper():4s} 最佳權重: XGB={w[0]:.3f} LGB={w[1]:.3f} CAT={w[2]:.3f}  (Val RMSE={best_val:.4f})")

    with open("models_ensemble/ensemble_weights.json", "w", encoding="utf-8") as f:
        json.dump(ensemble_weights, f, indent=2)
    print("💾 最佳集成權重已儲存到 models_ensemble/ensemble_weights.json")
    # ==========================================

    print("\n🎉 大軍集結完畢！集成權重已最佳化！")

if __name__ == "__main__":
    main()