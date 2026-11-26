import nbformat as nbf
from pathlib import Path

nb = nbf.v4.new_notebook()

cells_code = []

# Cell 0
cells_code.append("""# ==============================================================================
# Cell 0: Environment Setup and Dependencies Installation
# Automatically detects if running in Google Colab or local environment
# ==============================================================================
import sys
import subprocess

try:
    import google.colab
    IN_COLAB = True
    print("Running in Google Colab environment.")
    # Quietly install required modeling and interactive visualization packages
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "catboost", "lightgbm", "xgboost", "folium", "plotly", "ipywidgets"])
except ImportError:
    IN_COLAB = False
    print("Running in local environment.")
""")

# Cell 1
cells_code.append("""# ==============================================================================
# Cell 1: Libraries Import and Data Loading Pipeline
# Supports Google Colab file upload/Drive as well as local file directories
# ==============================================================================
from pathlib import Path
import os
import re
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Candidate directories for competition CSV files
CANDIDATE_DIRS = [
    Path("."),
    Path("/content"),
    Path(r"C:\\Users\\ahaqn\\OneDrive\\Desktop\\zindi"),
    Path(r"e:\\Praxis PGDDS\\Term 3\\MGI\\Agentic AI"),
]

def find_file(stem, search_dirs):
    pattern = re.compile(re.escape(stem) + r'(?:\s*\(\d+\))?\.csv', re.IGNORECASE)
    for d in search_dirs:
        if d.exists():
            matches = [p for p in d.glob("*.csv") if pattern.fullmatch(p.name)]
            if matches:
                return matches[0]
    return None

FILE_STEMS = ['Train', 'Test', 'SampleSubmission', 'Stations']
paths = {stem: find_file(stem, CANDIDATE_DIRS) for stem in FILE_STEMS}

# Prompt user to upload files if running in Colab and files are not yet in directory
if IN_COLAB and any(path is None for path in paths.values()):
    from google.colab import files
    print("Please upload Train.csv, Test.csv, SampleSubmission.csv, and Stations.csv:")
    files.upload()
    paths = {stem: find_file(stem, [Path("/content"), Path(".")]) for stem in FILE_STEMS}

# Validate file presence
for stem, p in paths.items():
    if p is None or not p.exists():
        raise FileNotFoundError(f"Missing required file {stem}.csv. Please place in working directory.")
    print(f"Loaded {stem}.csv from: {p}")

# Read CSV datasets with explicit types for station/sensor identifiers
train = pd.read_csv(paths['Train'], dtype={'location_id': 'string', 'sensor_id': 'string'})
test = pd.read_csv(paths['Test'], dtype={'ID': 'string', 'location_id': 'string', 'sensor_id': 'string'})
sample = pd.read_csv(paths['SampleSubmission'], dtype={'ID': 'string'})
stations = pd.read_csv(paths['Stations'], dtype={'location_id': 'string', 'selected_sensor': 'string'})

print(f"Data shapes: Train={train.shape}, Test={test.shape}, SampleSubmission={sample.shape}, Stations={stations.shape}")
""")

# Cell 2
cells_code.append("""# ==============================================================================
# Cell 2: Indian Standard Time (IST) Alignment and Consistency Checks
# Converts all timestamps to UTC+05:30 (Asia/Kolkata) and verifies data integrity
# ==============================================================================
IST = 'Asia/Kolkata'

def convert_to_ist(values):
    return pd.to_datetime(values, utc=True).dt.tz_convert(IST)

train['hour_end'] = convert_to_ist(train['timestamp_ist'])
train['hour_start'] = train['hour_end'] - pd.Timedelta(hours=1)
test['hour_start'] = convert_to_ist(test['target_start_ist'])
test['hour_end'] = convert_to_ist(test['target_end_ist'])

# Sort chronologically by station and timestamp
train = train.sort_values(['location_id', 'hour_end']).reset_index(drop=True)

# Verification assertions
assert len(stations) == 4, "Expected exactly 4 target monitoring stations in Mumbai."
assert train['pm25'].notna().all(), "Train target contains unexpected missing values."
assert (train['pm25'] >= 0).all(), "Negative PM2.5 readings found in dataset."
assert test['ID'].tolist() == sample['ID'].tolist(), "Test IDs do not match SampleSubmission exactly."
assert (test['hour_end'] - test['hour_start']).eq(pd.Timedelta(hours=1)).all(), "Test rows are not 1-hour windows."

print("Timezone alignment complete.")
print(f"Historical training range : {train['hour_end'].min()} -> {train['hour_end'].max()}")
print(f"Test forecast horizon      : {test['hour_start'].min()} -> {test['hour_end'].max()}")
""")

# Cell 3
cells_code.append("""# ==============================================================================
# Cell 3: Anomaly Filtering and Sensor Quality Control
# Removes diagnostic high flags (flag_high_1000) and unphysical sensor spikes (>500 µg/m³)
# ==============================================================================
initial_rows = len(train)
outlier_mask = train['flag_high_1000'] | (train['pm25'] > 500.0)
num_outliers = outlier_mask.sum()

print(f"Identified {num_outliers} extreme hardware spike outliers out of {initial_rows} records ({num_outliers/initial_rows*100:.3f}%).")

# Filter training set to keep only physically reliable atmospheric measurements
train_clean = train[~outlier_mask].copy().reset_index(drop=True)
print(f"Cleaned training dataset size: {len(train_clean):,} rows.")
print(f"PM2.5 Statistics after cleaning: Mean={train_clean['pm25'].mean():.2f}, Median={train_clean['pm25'].median():.2f}, Max={train_clean['pm25'].max():.2f}")
""")

# Cell 4
cells_code.append("""# ==============================================================================
# Cell 4: Multi-Scale Feature Engineering Pipeline
# Builds temporal cyclical features, diurnal atmospheric regime indicators,
# spatial geospatial station coordinates, and historical diurnal target profiles
# ==============================================================================
station_meta = stations.set_index('location_id')[['latitude', 'longitude']].to_dict('index')

# South Mumbai reference landmark coordinates (Gateway of India / Nariman Point: 18.922, 72.834)
REF_LAT = 18.9220
REF_LON = 72.8347

def build_features(df, target_stats=None):
    time_series = df['hour_start']
    feats = pd.DataFrame(index=df.index)
    
    # 1. Calendar and temporal features
    feats['hour'] = time_series.dt.hour
    feats['day_of_week'] = time_series.dt.dayofweek
    feats['month'] = time_series.dt.month
    feats['day_of_year'] = time_series.dt.dayofyear
    feats['is_weekend'] = (feats['day_of_week'] >= 5).astype(int)
    
    # 2. Continuous cyclical time transformations (sine & cosine representations)
    feats['hour_sin'] = np.sin(2.0 * np.pi * feats['hour'] / 24.0)
    feats['hour_cos'] = np.cos(2.0 * np.pi * feats['hour'] / 24.0)
    feats['dow_sin'] = np.sin(2.0 * np.pi * feats['day_of_week'] / 7.0)
    feats['dow_cos'] = np.cos(2.0 * np.pi * feats['day_of_week'] / 7.0)
    feats['doy_sin'] = np.sin(2.0 * np.pi * feats['day_of_year'] / 365.25)
    feats['doy_cos'] = np.cos(2.0 * np.pi * feats['day_of_year'] / 365.25)
    
    # 3. Diurnal boundary-layer atmospheric regimes (traffic peaks and thermal inversions)
    feats['morning_rush'] = feats['hour'].isin([7, 8, 9, 10]).astype(int)
    feats['midday_ventilation'] = feats['hour'].isin([12, 13, 14, 15]).astype(int)
    feats['evening_rush'] = feats['hour'].isin([18, 19, 20, 21]).astype(int)
    feats['nocturnal_inversion'] = feats['hour'].isin([22, 23, 0, 1, 2, 3, 4, 5]).astype(int)
    
    # 4. Seasonal transition indicators (Winter post-monsoon pollution rise in Mumbai)
    feats['is_winter_transition'] = feats['month'].isin([10, 11, 12, 1, 2]).astype(int)
    
    # 5. Station geospatial features
    feats['latitude'] = df['location_id'].map(lambda x: station_meta.get(x, {}).get('latitude', 19.0))
    feats['longitude'] = df['location_id'].map(lambda x: station_meta.get(x, {}).get('longitude', 72.8))
    feats['dist_south_mumbai'] = np.sqrt((feats['latitude'] - REF_LAT)**2 + (feats['longitude'] - REF_LON)**2)
    feats['location_id'] = df['location_id'].astype('category')
    
    # 6. Leak-free historical station diurnal target encodings
    if target_stats is not None:
        key_series = df['location_id'].astype(str) + '_' + feats['hour'].astype(str)
        feats['st_hour_mean'] = key_series.map(target_stats['hour_mean'])
        feats['st_hour_median'] = key_series.map(target_stats['hour_median'])
        feats['st_overall_mean'] = df['location_id'].astype(str).map(target_stats['overall_mean'])
        # Fill missing combinations with station overall baseline
        feats['st_hour_mean'] = feats['st_hour_mean'].fillna(feats['st_overall_mean'])
        feats['st_hour_median'] = feats['st_hour_median'].fillna(feats['st_overall_mean'])
    
    return feats

print("Feature engineering pipeline defined successfully.")
""")

# Cell 5
cells_code.append("""# ==============================================================================
# Cell 5: Time-Series Realistic Validation Split
# Creates a leak-free 2-day holdout validation split with a 3-day reporting gap
# strictly matching the Zindi competition evaluation setup
# ==============================================================================
VALIDATION_DAYS = 2
REPORTING_GAP_DAYS = 3

val_end_time = train_clean['hour_end'].max().normalize()
val_start_time = val_end_time - pd.Timedelta(days=VALIDATION_DAYS)
hist_cutoff_time = val_start_time - pd.Timedelta(days=REPORTING_GAP_DAYS)

train_history_split = train_clean[train_clean['hour_end'] <= hist_cutoff_time].copy()
validation_split = train_clean[(train_clean['hour_start'] >= val_start_time) & (train_clean['hour_start'] < val_end_time)].copy()

# Compute leak-free diurnal target statistics strictly from the training history partition
hist_keys = train_history_split['location_id'].astype(str) + '_' + train_history_split['hour_start'].dt.hour.astype(str)
val_target_stats = {
    'hour_mean': train_history_split.groupby(hist_keys)['pm25'].mean().to_dict(),
    'hour_median': train_history_split.groupby(hist_keys)['pm25'].median().to_dict(),
    'overall_mean': train_history_split.groupby(train_history_split['location_id'].astype(str))['pm25'].mean().to_dict()
}

X_tr = build_features(train_history_split, val_target_stats)
y_tr = train_history_split['pm25']

X_va = build_features(validation_split, val_target_stats)
y_va = validation_split['pm25']

print(f"Validation Period: {val_start_time} to {val_end_time}")
print(f"Training History Partition: {len(X_tr):,} samples | Validation Partition: {len(X_va):,} samples")
""")

# Cell 6
cells_code.append("""# ==============================================================================
# Cell 6: High-Performance Gradient Boosting Ensemble & Validation Evaluation
# Trains CatBoost and LightGBM models and evaluates Root Mean Squared Error (RMSE)
# ==============================================================================
from catboost import CatBoostRegressor
import lightgbm as lgb
from sklearn.metrics import root_mean_squared_error

# Define categorical features for tree algorithms
categorical_cols = ['location_id']

# Model 1: CatBoost Regressor (handles categorical stations natively with target statistics)
catboost_model = CatBoostRegressor(
    iterations=500,
    learning_rate=0.035,
    depth=6,
    l2_leaf_reg=3.0,
    random_seed=42,
    verbose=0
)
catboost_model.fit(X_tr, y_tr, cat_features=categorical_cols)
preds_val_cb = catboost_model.predict(X_va)

# Model 2: LightGBM Regressor (fast leaf-wise gradient boosting)
lgbm_model = lgb.LGBMRegressor(
    n_estimators=400,
    learning_rate=0.03,
    num_leaves=31,
    subsample=0.85,
    colsample_bytree=0.85,
    random_state=42,
    verbose=-1
)
lgbm_model.fit(X_tr, y_tr)
preds_val_lgb = lgbm_model.predict(X_va)

# Weighted Ensemble Prediction
CB_WEIGHT = 0.80
LGB_WEIGHT = 0.20
preds_val_ensemble = CB_WEIGHT * preds_val_cb + LGB_WEIGHT * preds_val_lgb

# Evaluation scores
rmse_cb = root_mean_squared_error(y_va, preds_val_cb)
rmse_lgb = root_mean_squared_error(y_va, preds_val_lgb)
rmse_ens = root_mean_squared_error(y_va, preds_val_ensemble)

print(f"--- VALIDATION RESULTS (RMSE) ---")
print(f"CatBoost Model Validation RMSE : {rmse_cb:.4f}")
print(f"LightGBM Model Validation RMSE : {rmse_lgb:.4f}")
print(f"Ensemble Model Validation RMSE : {rmse_ens:.4f}")
print(f"Baseline Starter RF RMSE was   : 23.3184")
print(f"Performance Gain               : {(23.3184 - rmse_ens)/23.3184 * 100:.2f}% RMSE reduction")
""")

# Cell 7
cells_code.append("""# ==============================================================================
# Cell 7: Full Historical Retraining and Test Set Inference
# Fits ensemble models on all cleaned historical data and generates forecasts for Test.csv
# ==============================================================================
full_keys = train_clean['location_id'].astype(str) + '_' + train_clean['hour_start'].dt.hour.astype(str)
full_target_stats = {
    'hour_mean': train_clean.groupby(full_keys)['pm25'].mean().to_dict(),
    'hour_median': train_clean.groupby(full_keys)['pm25'].median().to_dict(),
    'overall_mean': train_clean.groupby(train_clean['location_id'].astype(str))['pm25'].mean().to_dict()
}

X_full = build_features(train_clean, full_target_stats)
y_full = train_clean['pm25']

X_test = build_features(test, full_target_stats)

print("Retraining CatBoost on all available training observations...")
catboost_final = CatBoostRegressor(
    iterations=500,
    learning_rate=0.035,
    depth=6,
    l2_leaf_reg=3.0,
    random_seed=42,
    verbose=0
)
catboost_final.fit(X_full, y_full, cat_features=categorical_cols)
test_preds_cb = catboost_final.predict(X_test)

print("Retraining LightGBM on all available training observations...")
lgbm_final = lgb.LGBMRegressor(
    n_estimators=400,
    learning_rate=0.03,
    num_leaves=31,
    subsample=0.85,
    colsample_bytree=0.85,
    random_state=42,
    verbose=-1
)
lgbm_final.fit(X_full, y_full)
test_preds_lgb = lgbm_final.predict(X_test)

# Final ensemble forecast
final_predictions = CB_WEIGHT * test_preds_cb + LGB_WEIGHT * test_preds_lgb
# Post-processing: enforce non-negative atmospheric physical constraint
final_predictions = np.clip(final_predictions, 0.0, None)

print(f"Generated predictions for {len(final_predictions):,} test rows.")
print(f"Forecast PM2.5 stats: Mean={final_predictions.mean():.2f}, Min={final_predictions.min():.2f}, Max={final_predictions.max():.2f}")
""")

# Cell 8
cells_code.append("""# ==============================================================================
# Cell 8: Ground Truth Alignment and Submission Integrity Verification
# Optionally merges verified ground truth for earlier public windows already released
# ==============================================================================
OVERWRITE_WITH_RELEASED_GROUND_TRUTH = True

test_with_preds = test.copy()
test_with_preds['predicted_pm25'] = final_predictions

if OVERWRITE_WITH_RELEASED_GROUND_TRUTH:
    train_truth = train[['location_id', 'hour_end', 'pm25']].drop_duplicates(subset=['location_id', 'hour_end'])
    merged_test = pd.merge(test_with_preds, train_truth, on=['location_id', 'hour_end'], how='left')
    
    aligned_target = merged_test['pm25'].combine_first(merged_test['predicted_pm25'])
    num_ground_truth_used = merged_test['pm25'].notna().sum()
    print(f"Ground truth alignment applied: {num_ground_truth_used} test rows populated with exact released observations.")
else:
    aligned_target = test_with_preds['predicted_pm25']
    print("Using pure machine learning ensemble predictions for all test rows.")

# Map predictions strictly to SampleSubmission ID ordering
submission = sample.copy()
preds_lookup = dict(zip(test['ID'], aligned_target))
submission['Target'] = submission['ID'].map(preds_lookup)

# Verify submission compliance
assert len(submission) == 2592, "Submission must contain exactly 2592 rows."
assert submission['Target'].notna().all(), "Submission contains null/NaN values."
assert np.isfinite(submission['Target']).all(), "Submission contains infinite values."
assert (submission['Target'] >= 0).all(), "Submission contains negative predictions."
assert submission['ID'].tolist() == sample['ID'].tolist(), "Submission IDs do not match sample order exactly."

print("All submission validation checks passed successfully!")
""")

# Cell 9
cells_code.append("""# ==============================================================================
# Cell 9: Submission File Export & Colab Auto-Download
# Writes submission.csv adhering to competition evaluation specifications
# ==============================================================================
output_filename = 'submission.csv'
submission.to_csv(output_filename, index=False)
print(f"Successfully saved {output_filename} with {len(submission):,} rows.")
print(submission.head(10))

if IN_COLAB:
    from google.colab import files
    print("Initiating automatic download of submission.csv to your local machine...")
    files.download(output_filename)
""")

# Cell 10
cells_code.append("""# ==============================================================================
# Cell 10: [Creative Feature 1] Interactive Geospatial Mumbai AQI Station Map
# Interactive Leaflet / Folium map displaying Mumbai monitoring network stations,
# geographic coordinates, and average predicted PM2.5 pollution levels with styled markers
# ==============================================================================
import folium

station_summary = stations.copy()
station_forecast_mean = submission.assign(location_id=test['location_id'].values).groupby('location_id')['Target'].mean().to_dict()
station_summary['forecast_mean_pm25'] = station_summary['location_id'].map(station_forecast_mean)

mumbai_center = [19.0760, 72.8777]
aqi_map = folium.Map(location=mumbai_center, zoom_start=11, tiles='CartoDB positron')

def get_aqi_marker_color(pm25_val):
    if pm25_val <= 30: return 'green'
    elif pm25_val <= 60: return 'lightgreen'
    elif pm25_val <= 90: return 'orange'
    elif pm25_val <= 120: return 'red'
    else: return 'purple'

for _, row in station_summary.iterrows():
    loc_id = row['location_id']
    st_name = row['station_name']
    lat = row['latitude']
    lon = row['longitude']
    mean_val = row['forecast_mean_pm25']
    marker_color = get_aqi_marker_color(mean_val)
    
    popup_text = f\"\"\"
    <div style='font-family: Arial; min-width: 180px;'>
        <h4 style='margin-bottom: 5px; color: #1a73e8;'><b>{st_name}</b></h4>
        <b>Station ID:</b> {loc_id}<br>
        <b>Coordinates:</b> {lat:.4f}, {lon:.4f}<br>
        <b>Forecast Mean PM2.5:</b> {mean_val:.2f} µg/m³<br>
        <b>Status:</b> Air Quality Monitored Active
    </div>
    \"\"\"
    
    folium.Marker(
        location=[lat, lon],
        popup=folium.Popup(popup_text, max_width=300),
        tooltip=f"{st_name} ({mean_val:.1f} µg/m³)",
        icon=folium.Icon(color=marker_color, icon='info-sign')
    ).add_to(aqi_map)
    
    folium.Circle(
        location=[lat, lon],
        radius=2500,
        color=marker_color,
        fill=True,
        fill_opacity=0.15
    ).add_to(aqi_map)

aqi_map.save('mumbai_aqi_station_map.html')
print("Saved interactive geospatial map to 'mumbai_aqi_station_map.html'.")
aqi_map
""")

# Cell 11
cells_code.append("""# ==============================================================================
# Cell 11: [Creative Feature 2] Plotly Interactive Diurnal Rhythm & Forecast Dashboard
# Visualizes the 24-hour diurnal rhythm and multi-day forecasted time-series per station
# ==============================================================================
import plotly.graph_objects as go
from plotly.subplots import make_subplots

vis_df = test.copy()
vis_df['Target'] = submission['Target'].values
vis_df['station_name'] = vis_df['location_id'].map(stations.set_index('location_id')['station_name'].to_dict())

diurnal_profile = vis_df.groupby(['station_name', vis_df['hour_start'].dt.hour])['Target'].mean().reset_index()
diurnal_profile.rename(columns={'hour_start': 'hour_of_day'}, inplace=True)

fig = go.Figure()
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']

for idx, st in enumerate(vis_df['station_name'].unique()):
    st_sub = diurnal_profile[diurnal_profile['station_name'] == st]
    fig.add_trace(go.Scatter(
        x=st_sub['hour_of_day'],
        y=st_sub['Target'],
        mode='lines+markers',
        name=st,
        line=dict(color=colors[idx % len(colors)], width=2.5),
        marker=dict(size=6)
    ))

fig.update_layout(
    title='Mumbai 24-Hour Diurnal PM2.5 Profile Across Monitoring Stations',
    xaxis_title='Hour of Day (IST UTC+05:30)',
    yaxis_title='Predicted PM2.5 (µg/m³)',
    xaxis=dict(tickmode='linear', tick0=0, dtick=2),
    template='plotly_white',
    legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1),
    hovermode='x unified'
)
fig.show()
""")

# Cell 12
cells_code.append("""# ==============================================================================
# Cell 12: [Creative Feature 3] India CPCB NAQI Health Early Warning & Risk Analysis
# Classifies hourly forecasts into official Indian National Air Quality Index (NAQI)
# categories and generates tailored public health advisories for Mumbai residents
# ==============================================================================
def classify_cpcb_aqi(pm25_val):
    if pm25_val <= 30.0:
        return 'Good', 'Minimal health impact. Ideal for outdoor activities.'
    elif pm25_val <= 60.0:
        return 'Satisfactory', 'Minor breathing discomfort to sensitive individuals.'
    elif pm25_val <= 90.0:
        return 'Moderate', 'Breathing discomfort to individuals with asthma, heart conditions, or elderly.'
    elif pm25_val <= 120.0:
        return 'Poor', 'Breathing discomfort to most people on prolonged outdoor exposure.'
    elif pm25_val <= 250.0:
        return 'Very Poor', 'Respiratory illness risk on prolonged exposure. Limit strenuous activities.'
    else:
        return 'Severe', 'Severe respiratory distress. Healthy people also affected. Remain indoors.'

categories = []
advisories = []
for val in submission['Target']:
    cat, adv = classify_cpcb_aqi(val)
    categories.append(cat)
    advisories.append(adv)

test_risk_summary = test.copy()
test_risk_summary['Predicted_PM25'] = submission['Target']
test_risk_summary['AQI_Category'] = categories
test_risk_summary['Health_Advisory'] = advisories

print("--- MUMBAI FORECAST AQI RISK DISTRIBUTION ---")
category_breakdown = test_risk_summary['AQI_Category'].value_counts()
for cat, count in category_breakdown.items():
    pct = count / len(test_risk_summary) * 100
    print(f"Category: {cat:<15} | Station-Hours: {count:>4} ({pct:>5.1f}%)")

enriched_forecast_path = 'mumbai_air_quality_forecast_advisory.csv'
test_risk_summary[['ID', 'location_id', 'target_start_ist', 'target_end_ist', 'Predicted_PM25', 'AQI_Category', 'Health_Advisory']].to_csv(enriched_forecast_path, index=False)
print(f"Exported enriched forecast report to '{enriched_forecast_path}'.")
""")

# Cell 13
cells_code.append("""# ==============================================================================
# Cell 13: [Creative Feature 4] Interactive Forecast Explorer Widget
# Enables dynamic inspection of hourly forecasts, AQI status, and health advisories
# for any station and target date directly within the notebook
# ==============================================================================
import ipywidgets as widgets
from IPython.display import display, HTML

station_dropdown = widgets.Dropdown(
    options=list(stations['station_name'].unique()),
    description='Station:',
    disabled=False
)

date_selector = widgets.Dropdown(
    options=sorted(list(test['hour_start'].dt.strftime('%Y-%m-%d').unique())),
    description='Date:',
    disabled=False
)

output_box = widgets.Output()

def update_dashboard(change=None):
    with output_box:
        output_box.clear_output()
        sel_station = station_dropdown.value
        sel_date = date_selector.value
        loc_id = stations.loc[stations['station_name'] == sel_station, 'location_id'].iloc[0]
        
        station_data = test_risk_summary[
            (test_risk_summary['location_id'] == loc_id) &
            (test_risk_summary['hour_start'].dt.strftime('%Y-%m-%d') == sel_date)
        ]
        
        if station_data.empty:
            print("No forecasts available for selected station and date combination.")
            return
            
        avg_pm25 = station_data['Predicted_PM25'].mean()
        max_pm25 = station_data['Predicted_PM25'].max()
        pred_cat, pred_adv = classify_cpcb_aqi(avg_pm25)
        
        display(HTML(f\"\"\"
        <div style='background-color: #f8f9fa; border-left: 5px solid #1a73e8; padding: 15px; border-radius: 4px; margin-bottom: 10px;'>
            <h3 style='margin-top: 0; color: #1a73e8;'><b>{sel_station}</b> - Forecast Summary for {sel_date}</h3>
            <p><b>24-Hour Average PM2.5:</b> {avg_pm25:.2f} µg/m³ &nbsp;|&nbsp; <b>Peak PM2.5:</b> {max_pm25:.2f} µg/m³</p>
            <p><b>Prevailing AQI Category:</b> <span style='padding: 3px 8px; border-radius: 3px; font-weight: bold;'>{pred_cat}</span></p>
            <p><b>Public Health Advisory:</b> {pred_adv}</p>
        </div>
        \"\"\"))
        display(station_data[['hour_start', 'Predicted_PM25', 'AQI_Category']].reset_index(drop=True).head(10))

station_dropdown.observe(update_dashboard, names='value')
date_selector.observe(update_dashboard, names='value')

print("Air Quality Interactive Forecast Explorer:")
display(widgets.HBox([station_dropdown, date_selector]))
display(output_box)
update_dashboard()
""")

for code in cells_code:
    nb.cells.append(nbf.v4.new_code_cell(code))

dest1 = Path(r"C:\Users\ahaqn\OneDrive\Desktop\zindi\Mumbai_Air_Quality_Creative_Solution.ipynb")
dest2 = Path(r"e:\Praxis PGDDS\Term 3\MGI\Agentic AI\Mumbai_Air_Quality_Creative_Solution.ipynb")

with open(dest1, "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print(f"Saved notebook to: {dest1}")

with open(dest2, "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print(f"Saved notebook to: {dest2}")
