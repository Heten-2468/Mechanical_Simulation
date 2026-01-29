import pandas as pd
import numpy as np
import xgboost as xgb
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
from scipy.interpolate import griddata
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
import os
import glob
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# --- CONFIGURATION ---
DATA_FOLDER = 'Data_Hydrogen'
RESULTS_DIR = 'Graphs/Hydrogen_Final'
os.makedirs(RESULTS_DIR, exist_ok=True)

# Experimental Conditions Mapping
RUN_TO_H_MAP = {
    'Run 1.xlsx': 0,    'Run 2.xlsx': 7,    'Run 3.xlsx': 10,
    'Run 4.xlsx': 15,   'Run 5.xlsx': 20,   'Run 6.xlsx': 25,
    'Run 7.xlsx': 30,   'Run 8.xlsx': 35
}

def analyze_segment_pressure(segment):
    """
    Robustly identify the Cylinder Pressure column in a segment.
    Criteria: Max > 20 bar, Min > -20 bar (Sensor offset allowed).
    """
    best_col = None
    max_score = -1
    for col in segment.columns:
        try:
            vals = pd.to_numeric(segment[col], errors='coerce').dropna()
            if len(vals) < 100: continue
            mx = vals.max()
            mn = vals.min()
            
            if 20 < mx < 300 and mn > -20:
                score = mx
                if score > max_score:
                    max_score = score
                    best_col = col
        except:
            continue
            
    if best_col is not None:
        return pd.to_numeric(segment[best_col], errors='coerce').values
    return None

def load_and_process_runs():
    """
    Load all Run files, segment them by Load, and extract Pmax/ROPR features.
    Applies Window-51 Savitzky-Golay smoothing to handle sensor noise.
    """
    run_files = sorted(glob.glob(os.path.join(DATA_FOLDER, 'Run *.xlsx')))
    all_data = []

    print(f"Loading {len(run_files)} Run files from {DATA_FOLDER}...")

    for file_path in run_files:
        fname = os.path.basename(file_path)
        h_val = RUN_TO_H_MAP.get(fname, 0)
        # print(f"  Processing {fname} (H={h_val})...")
        
        try:
            df = pd.read_excel(file_path, sheet_name='Pressure Data', header=None, skiprows=1)
            
            # Detect Load Segments via Index Resets
            resets = []
            for c in range(min(5, df.shape[1])):
                try:
                    vals = pd.to_numeric(df[c], errors='coerce').fillna(0).values
                    diffs = np.diff(vals)
                    r = np.where(diffs < -100)[0] 
                    if len(r) > 3: 
                        resets = r; break
                except: continue
            
            if len(resets) == 0: 
                starts, ends = [0], [len(df)-1]
            else: 
                starts, ends = [0] + (resets + 1).tolist(), resets.tolist() + [len(df)-1]
            
            # Expected Loads per File
            loads = [0, 25, 50, 75, 100]
            valid_count = 0
            
            for i, (s, e) in enumerate(zip(starts, ends)):
                if (e - s) < 500: continue # Skip short fragments
                
                seg = df.iloc[s:e+1]
                P = analyze_segment_pressure(seg)
                
                if P is not None:
                    # Smoothing
                    try:
                        win_len = 51 if len(P) > 55 else 11
                        P_smooth = savgol_filter(P, win_len, 3)
                        resolution = 720.0 / len(P) # Assume 720 degree cycle
                        
                        # Feature Calculation
                        ROPR = np.gradient(P_smooth) / resolution
                        max_p = np.max(P)
                        max_ropr = np.max(np.abs(ROPR))
                        
                        load = loads[valid_count] if valid_count < 5 else 100
                        
                        if max_p > 20: 
                            all_data.append({
                                'Load': load, 
                                'H_Duration': h_val, 
                                'Pmax': max_p, 
                                'Max_ROPR': max_ropr
                            })
                            valid_count += 1
                    except: pass
        except Exception as e:
            print(f"  Error reading {fname}: {e}")

    return pd.DataFrame(all_data)

def train_and_validate(df):
    """
    Train XGBoost model and perform Leave-One-Out Cross-Validation.
    """
    print("\nTraining XGBoost Model...")
    X = df[['Load', 'H_Duration']]
    y = df['Max_ROPR']
    
    # LOO-CV
    loo = LeaveOneOut()
    maes = []
    
    for train_index, test_index in loo.split(X):
        X_train, X_test = X.iloc[train_index], X.iloc[test_index]
        y_train, y_test = y.iloc[train_index], y.iloc[test_index]
        
        model = xgb.XGBRegressor(n_estimators=100, learning_rate=0.05, n_jobs=1)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        maes.append(mean_absolute_error(y_test, y_pred))
        
    mean_mae = np.mean(maes)
    print(f"  > Cross-Validation MAE: +/- {mean_mae:.2f} bar/deg")
    
    # Final Model Training
    final_model = xgb.XGBRegressor(n_estimators=200, learning_rate=0.05)
    final_model.fit(X, y)
    
    # Pmax Model
    pmax_model = xgb.XGBRegressor(n_estimators=200, learning_rate=0.05)
    pmax_model.fit(X, df['Pmax'])
    
    return final_model, pmax_model, mean_mae

def train_polynomial_trend(df):
    """
    Train Polynomial Regression (Deg 2) for physical extrapolation capabilities.
    """
    print("Training Polynomial Trend Model...")
    # Train only on 100% Load data for trend line
    df_100 = df[df.Load == 100]
    X_poly = df_100[['H_Duration']]
    y_ropr = df_100['Max_ROPR']
    y_pmax = df_100['Pmax']
    
    poly = PolynomialFeatures(degree=2)
    X_encoded = poly.fit_transform(X_poly)
    
    poly_ropr = LinearRegression()
    poly_ropr.fit(X_encoded, y_ropr)
    
    poly_pmax = LinearRegression()
    poly_pmax.fit(X_encoded, y_pmax)
    
    return poly_ropr, poly_pmax, poly

def generate_visualizations(df, xgb_model, pmax_model, poly_models, mae):
    """
    Generate extensive plots: Prediction, Extrapolation, Contours.
    """
    poly_ropr, poly_pmax, poly_feat = poly_models
    
    # 1. Prediction (H0-H100)
    h_grid = np.linspace(0, 100, 300).reshape(-1, 1)
    X_pred_xgb = pd.DataFrame({'Load': [100]*300, 'H_Duration': h_grid.flatten()})
    
    # XGB Predictions
    pred_xgb = xgb_model.predict(X_pred_xgb)
    
    # Poly Predictions
    X_pred_poly = poly_feat.transform(h_grid)
    pred_poly = poly_ropr.predict(X_pred_poly)
    pred_pmax_poly = poly_pmax.predict(X_pred_poly)
    
    # Threshold
    baseline_ropr = df[(df.H_Duration==0) & (df.Load==100)]['Max_ROPR'].mean()
    threshold = baseline_ropr * 1.5 if not np.isnan(baseline_ropr) else 27.4
    
    # Plot ROPR
    plt.figure(figsize=(12, 6))
    plt.plot(h_grid, pred_xgb, 'b--', linewidth=2, label='XGBoost (Conservative)')
    plt.plot(h_grid, pred_poly, 'r-', linewidth=3, label='Poly-Trend (Physical Extrapolation)')
    plt.axhline(threshold, color='k', linestyle=':', label=f'Knock Threshold ({threshold:.1f})')
    plt.scatter(df[df.Load==100].H_Duration, df[df.Load==100].Max_ROPR, c='k', s=50, label='Actual Data')
    plt.title(f'Knock Prediction (H0-H100) | CV Error: +/- {mae:.2f}')
    plt.xlabel('Hydrogen Duration'); plt.ylabel('Max ROPR (bar/deg)')
    plt.legend(); plt.grid(True, alpha=0.3)
    plt.savefig(f'{RESULTS_DIR}/final_prediction_H100.png')
    
    # Plot Pmax
    plt.figure(figsize=(12, 6))
    plt.plot(h_grid, pred_pmax_poly, 'g-', linewidth=3, label='Poly-Trend')
    plt.scatter(df[df.Load==100].H_Duration, df[df.Load==100].Pmax, c='k', label='Actual Data')
    plt.title('Peak Pressure Prediction (H0-H100)')
    plt.xlabel('Hydrogen Duration'); plt.ylabel('Peak Pressure (bar)')
    plt.legend(); plt.grid(True, alpha=0.3)
    plt.savefig(f'{RESULTS_DIR}/final_pmax_H100.png')

    # 2. Contour Map (Load vs Hydrogen)
    plt.figure(figsize=(10, 8))
    x = df['H_Duration']
    y = df['Load']
    z = df['Max_ROPR']
    
    xi = np.linspace(x.min(), x.max(), 100)
    yi = np.linspace(y.min(), y.max(), 100)
    Xi, Yi = np.meshgrid(xi, yi)
    Zi = griddata((x, y), z, (Xi, Yi), method='cubic')
    
    cp = plt.contourf(Xi, Yi, Zi, cmap='inferno', levels=20)
    plt.colorbar(cp, label='Max ROPR (bar/deg)')
    plt.scatter(x, y, c='white', edgecolors='k', s=20, alpha=0.5)
    plt.title('Combustion Intensity Map: Load vs Hydrogen')
    plt.xlabel('Hydrogen Duration'); plt.ylabel('Engine Load (%)')
    plt.savefig(f'{RESULTS_DIR}/load_hydrogen_contour.png')
    
    print(f"Visualizations saved to {RESULTS_DIR}")

def main():
    print("--- HYDROGEN PREDICTION MODEL START ---")
    
    # 1. Load Data
    df = load_and_process_runs()
    if df.empty:
        print("Fatal: No data extracted.")
        return
    else:
        print(f"  > Extracted {len(df)} data points.")
        csv_path = os.path.join(RESULTS_DIR, 'training_data.csv')
        df.to_csv(csv_path, index=False)
        print(f"  > Saved training data to {csv_path}")

    # 2. Train Models
    xgb_model, pmax_model, mae = train_and_validate(df)
    poly_ropr, poly_pmax, poly_feat = train_polynomial_trend(df)
    
    # 3. Generate Output
    generate_visualizations(df, xgb_model, pmax_model, (poly_ropr, poly_pmax, poly_feat), mae)
    
    print("--- ANALYSIS COMPLETE ---")

if __name__ == "__main__":
    main()
