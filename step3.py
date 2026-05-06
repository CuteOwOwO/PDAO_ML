import pandas as pd
import numpy as np
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRegressor
import pickle
import os
import subprocess
import json

TESTCASE_DIR = "ML_TEST/public"
PREDICTION_DIR = "ML_TEST/prediction"
_PI = 3.14159265358979

def preprocess_features_for_test(df, cat_mapping, te_mapping, roll_mapping):
    """完整前處理: 時間特徵 + 漏斗特徵 + TE + Rolling + 類別編碼"""
    if 'Date' in df.columns:
        df['Date'] = pd.to_datetime(df['Date'])
        df['Month']      = df['Date'].dt.month
        df['DayOfWeek']  = df['Date'].dt.dayofweek
        df['WeekOfYear'] = df['Date'].dt.isocalendar().week.astype(int)
        df['DayOfYear']  = df['Date'].dt.dayofyear
        df['IsWeekend']  = (df['Date'].dt.weekday >= 5).astype(int)
        df['Quarter']    = df['Date'].dt.quarter
        # 循環編碼
        df['Month_sin']     = np.sin(2 * _PI * df['Month'] / 12)
        df['Month_cos']     = np.cos(2 * _PI * df['Month'] / 12)
        df['DayOfWeek_sin'] = np.sin(2 * _PI * df['DayOfWeek'] / 7)
        df['DayOfWeek_cos'] = np.cos(2 * _PI * df['DayOfWeek'] / 7)
        df = df.drop(columns=['Date'])

    if 'crawler_time' in df.columns:
        df = df.drop(columns=['crawler_time'])

    # 漏斗與互動特徵
    if 'ViewContent' in df.columns and 'AddToCart' in df.columns:
        df['Funnel_View_to_Cart'] = np.where(df['ViewContent'] == 0, 0.0, df['AddToCart'] / df['ViewContent'])
    if 'AddToCart' in df.columns and 'Purchase' in df.columns:
        df['Funnel_Cart_to_Purchase'] = np.where(df['AddToCart'] == 0, 0.0, df['Purchase'] / df['AddToCart'])
    if 'Reach' in df.columns:
        df['Engagement_Rate'] = np.where(df['Reach'] == 0, 0.0,
            (df['Post_engagements'] + df['Post_reactions'] + df['Post_comments']) / df['Reach'])
    if 'Placement' in df.columns and 'Device_platform' in df.columns:
        df['Cross_Placement_Device'] = df['Placement'].astype(str) + "_" + df['Device_platform'].astype(str)

    # 動態從 te_mapping 讀取 te_cols，與 step1new.py 保持一致
    te_cols = [col for col in te_mapping.keys()]
    target_cols = ['target_cost_log', 'target_CTR_log', 'target_CPC_log']
    for col in te_cols:
        for tgt in target_cols:
            col_name = f"{col}_TE_{tgt}"
            mapping = te_mapping.get(col, {}).get(tgt, {})
            global_mean = mapping.get("_GLOBAL_MEAN_", 0.0)
            df[col_name] = df[col].astype(str).map(mapping).fillna(global_mean)

    # 🌟 新增: 套用 Rolling 特徵 (用 entity 历史平均作為代理)
    for roll_col, info in roll_mapping.items():
        entity    = info["entity"]
        val_map   = info["values"]
        glob_mean = info["_GLOBAL_MEAN_"]
        df[roll_col] = df[entity].astype(str).map(val_map).fillna(glob_mean)

    # 類別特徵編碼
    for col in df.columns:
        if col in cat_mapping:
            df[col] = df[col].fillna("UNKNOWN").astype(str)
            df[col] = pd.Categorical(df[col], categories=cat_mapping[col])
    return df


def load_models(target):
    xgb_m = xgb.XGBRegressor()
    xgb_m.load_model(f"models_ensemble/xgb_{target}.json")
    lgb_m = lgb.Booster(model_file=f"models_ensemble/lgb_{target}.txt")
    cat_m = CatBoostRegressor()
    cat_m.load_model(f"models_ensemble/cat_{target}.cbm")
    return xgb_m, lgb_m, cat_m


def predict_ensemble(xgb_m, lgb_m, cat_m, X_test, cat_features, weights, ridge_meta=None):
    """集成預測：優先使用 Ridge meta-learner，否則退回 SLSQP 加權。"""
    pred_xgb = xgb_m.predict(X_test)
    pred_lgb = lgb_m.predict(X_test)

    X_test_cat = X_test.copy()
    for col in cat_features:
        X_test_cat[col] = X_test_cat[col].astype(str)
    pred_cat = cat_m.predict(X_test_cat)

    if ridge_meta is not None:
        level1 = np.column_stack([pred_xgb, pred_lgb, pred_cat])
        level1_scaled = ridge_meta['scaler'].transform(level1)
        return ridge_meta['ridge'].predict(level1_scaled)

    w = np.array(weights, dtype=float)
    w = np.clip(w, 0, None)
    w = w / w.sum()
    return w[0]*pred_xgb + w[1]*pred_lgb + w[2]*pred_cat


def main():
    print("📥 正在載入三劍客模型陣列...")

    with open("models_ensemble/cat_mapping.json", "r", encoding="utf-8") as f:
        cat_mapping = json.load(f)
    cat_features = list(cat_mapping.keys())

    with open("models_ensemble/te_mapping.json", "r", encoding="utf-8") as f:
        te_mapping = json.load(f)

    with open("models_ensemble/roll_mapping.json", "r", encoding="utf-8") as f:
        roll_mapping = json.load(f)

    # 載入 Ridge meta-learner (若存在則優先使用)
    ridge_models = {}
    for t in ["cost", "ctr", "cpc"]:
        pkl_path = f"models_ensemble/ridge_{t}.pkl"
        if os.path.exists(pkl_path):
            with open(pkl_path, "rb") as f:
                ridge_models[t] = pickle.load(f)
    if ridge_models:
        print(f"🧠 成功載入 Ridge meta-learner ({len(ridge_models)} 個目標)!")
    else:
        print("⚠️  未找到 Ridge 模型，退回 SLSQP 加權")

    # 載入最佳集成權重 (fallback)
    weights_file = "models_ensemble/ensemble_weights.json"
    if os.path.exists(weights_file):
        with open(weights_file, "r", encoding="utf-8") as f:
            ensemble_weights = json.load(f)
        print("🎉 成功載入最佳集成權重!")
        for t, w in ensemble_weights.items():
            print(f"   {t}: XGB={w[0]:.3f} LGB={w[1]:.3f} CAT={w[2]:.3f}")
    else:
        print("⚠️  未找到 ensemble_weights.json，改用等權重")
        ensemble_weights = {
            "cost": [1/3, 1/3, 1/3],
            "ctr":  [1/3, 1/3, 1/3],
            "cpc":  [1/3, 1/3, 1/3],
        }

    xgb_cost, lgb_cost, cat_cost = load_models("cost")
    xgb_ctr,  lgb_ctr,  cat_ctr  = load_models("ctr")
    xgb_cpc,  lgb_cpc,  cat_cpc  = load_models("cpc")

    features = xgb_cost.feature_names_in_

    print("🚀 啟動加權集成批次預測...")
    for i in range(1, 51):
        test_file = os.path.join(TESTCASE_DIR, f"testcase{i}.csv")
        df_test = pd.read_csv(test_file)

        X_test = preprocess_features_for_test(df_test, cat_mapping, te_mapping, roll_mapping)
        X_test = X_test[features]

        pred_cost_log = predict_ensemble(xgb_cost, lgb_cost, cat_cost, X_test, cat_features, ensemble_weights["cost"], ridge_models.get("cost"))
        pred_ctr_log  = predict_ensemble(xgb_ctr,  lgb_ctr,  cat_ctr,  X_test, cat_features, ensemble_weights["ctr"],  ridge_models.get("ctr"))
        pred_cpc_log  = predict_ensemble(xgb_cpc,  lgb_cpc,  cat_cpc,  X_test, cat_features, ensemble_weights["cpc"],  ridge_models.get("cpc"))

        pred_cost = np.clip(np.expm1(pred_cost_log), 0, None)
        pred_ctr  = np.clip(np.expm1(pred_ctr_log),  0, None)
        pred_cpc  = np.clip(np.expm1(pred_cpc_log),  0, None)

        out_df = pd.DataFrame({'cost': pred_cost, 'ctr': pred_ctr, 'cpc': pred_cpc})
        out_df.to_csv(os.path.join(PREDICTION_DIR, f"{i}.out"), sep=' ', index=False, header=False)

        if i % 10 == 0:
            print(f"   已完成 {i}/50 份測資...")

    print("✅ 預測完畢，開始打包！")
    try:
        subprocess.run(["python", "converter.py"], cwd="ML_TEST", check=True)
        print("🎉 成功！加權集成版 ML_TEST/submit.py 已產生！")
    except Exception as e:
        print(f"⚠️ 打包失敗: {e}")


if __name__ == "__main__":
    main()