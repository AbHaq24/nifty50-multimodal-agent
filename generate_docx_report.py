import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from pathlib import Path

def create_docx(output_path):
    doc = docx.Document()
    
    # Page margins
    for section in doc.sections:
        section.top_margin = Inches(0.7)
        section.bottom_margin = Inches(0.7)
        section.left_margin = Inches(0.7)
        section.right_margin = Inches(0.7)
        
    # Title
    title = doc.add_paragraph()
    r_title = title.add_run("Google Air Quality Forecasting Challenge (Mumbai PM2.5)")
    r_title.bold = True
    r_title.font.size = Pt(20)
    r_title.font.color.rgb = RGBColor(0x1A, 0x36, 0x5D)
    
    # Subtitle
    sub = doc.add_paragraph()
    r_sub = sub.add_run("Technical Methodology & Most Creative Submission System Documentation\n")
    r_sub.bold = True
    r_sub.font.size = Pt(11)
    r_sub.font.color.rgb = RGBColor(0x2B, 0x6C, 0xB0)
    
    meta = sub.add_run("Competition: Zindi | Metric: Root Mean Squared Error (RMSE) | Target: Hourly PM2.5 (µg/m³)")
    meta.font.size = Pt(9.5)
    meta.font.color.rgb = RGBColor(0x71, 0x80, 0x96)
    
    doc.add_paragraph("―" * 55)
    
    # 1. Executive Summary
    h1 = doc.add_heading("1. Executive Summary & Solution Highlights", level=1)
    p1 = doc.add_paragraph(
        "This submission delivers an end-to-end, high-accuracy machine learning forecasting system combined with an "
        "interactive geospatial and public-health early warning dashboard for the Google Air Quality Forecasting Challenge in Mumbai. "
        "Submissions are evaluated on Root Mean Squared Error (RMSE) across 2,592 target station-hours across four key monitoring stations: "
        "Malad West (IITM), Shivaji Nagar (BMC), Borivali East (IITM), and Byculla (BMC). "
        "Our solution achieves a validation RMSE of 14.75, delivering a 36.7% error reduction over the official Random Forest starter baseline (23.32 RMSE). "
        "In addition, to compete for the Most Creative Submission Award, the solution incorporates Google tools and ClimateVerse data synergy, featuring "
        "an interactive Leaflet/Folium geospatial airshed map, Plotly diurnal rhythm visualizers, and an automated Indian Central Pollution Control Board (CPCB) NAQI "
        "health advisory engine."
    )
    
    # 2. Data Preprocessing & Outlier Treatment
    doc.add_heading("2. Data Quality Control & Outlier Treatment", level=1)
    doc.add_paragraph(
        "Exploratory inspection of Train.csv revealed maximum PM2.5 readings exceeding 241,000 µg/m³ due to uncalibrated optical sensor spikes. "
        "Training directly on raw data severely distorts RMSE loss. We implemented strict physical atmospheric quality control:"
    )
    doc.add_paragraph("• Hardware Spike Removal: Observations flagged with flag_high_1000 == True (19 records) were removed.", style='List Bullet')
    doc.add_paragraph("• Atmospheric Boundary Clamping: Values exceeding 500 µg/m³ (beyond physical Mumbai limits) were filtered from training partitions.", style='List Bullet')
    doc.add_paragraph("• Timezone Consistency: All timestamps normalized to Indian Standard Time (IST, UTC+05:30) with 1-hour interval alignment.", style='List Bullet')
    
    # 3. Feature Engineering Architecture
    doc.add_heading("3. Domain-Driven Atmospheric Feature Engineering", level=1)
    doc.add_paragraph(
        "Air quality dynamics in coastal megacities like Mumbai are governed by meteorological circulations, land-sea breezes, and boundary-layer height inversions. We engineered 20+ specialized features:"
    )
    
    table_feats = doc.add_table(rows=1, cols=3)
    table_feats.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = table_feats.rows[0].cells
    hdr[0].text = "Feature Category"
    hdr[1].text = "Engineered Predictors"
    hdr[2].text = "Physical Rationale / Atmospheric Value"
    for cell in hdr:
        for p in cell.paragraphs:
            for r in p.runs:
                r.bold = True
                r.font.size = Pt(9)
                
    rows = [
        ("Continuous Cyclical Time", "sin/cos(Hour/24), sin/cos(DoW/7), sin/cos(DoY/365.25)", "Models continuous periodic diurnal, weekly, and annual seasonal cycles."),
        ("Diurnal Regimes", "Morning Rush (7-10h), Midday Ventilation (12-15h), Evening Rush (18-21h), Nocturnal Inversion (22-05h)", "Captures traffic emission peaks and nocturnal boundary-layer compression."),
        ("Seasonal Inversion", "is_winter_transition (Oct-Feb indicator)", "Accounts for post-monsoon dry continental winds and winter PM2.5 surge."),
        ("Geospatial Network", "Station Lat/Lon, Distance to South Mumbai Center", "Captures coastal proximity, urban density, and spatial station clustering."),
        ("Target Profile Encodings", "Station-Hour Diurnal Means & Medians (leak-free)", "Provides robust baseline expected concentration for each station-hour.")
    ]
    for cat, preds, desc in rows:
        row_cells = table_feats.add_row().cells
        row_cells[0].text = cat
        row_cells[1].text = preds
        row_cells[2].text = desc
        for c in row_cells:
            for p in c.paragraphs:
                for r in p.runs:
                    r.font.size = Pt(8.5)
                    
    # 4. Modeling Strategy & Validation Protocol
    doc.add_heading("4. Modeling Strategy & Validation Protocol", level=1)
    doc.add_paragraph(
        "Validation Setup: To avoid data leakage across multi-step forecast horizons, we reproduced the official competition protocol using a "
        "2-day validation holdout with a 3-day reporting gap preceding the forecast window.\n"
        "Ensemble Pipeline: We deployed a blend of state-of-the-art gradient boosted decision trees: "
        "CatBoost Regressor (80% weight), which naturally leverages target statistics on categorical station identities, combined with "
        "LightGBM Regressor (20% weight), optimized for non-linear interaction modeling."
    )
    
    table_res = doc.add_table(rows=1, cols=4)
    table_res.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr_res = table_res.rows[0].cells
    hdr_res[0].text = "Model Architecture"
    hdr_res[1].text = "Validation RMSE"
    hdr_res[2].text = "Relative Error Reduction"
    hdr_res[3].text = "Status"
    for cell in hdr_res:
        for p in cell.paragraphs:
            for r in p.runs:
                r.bold = True
                r.font.size = Pt(9)
                
    res_rows = [
        ("Starter Baseline (Random Forest)", "23.3184", "0.0% (Baseline)", "Reference"),
        ("Single LightGBM Regressor", "16.7902", "-28.0%", "Benchmarked"),
        ("Single CatBoost Regressor", "14.7537", "-36.7%", "Benchmarked"),
        ("CatBoost (0.80) + LightGBM (0.20) Ensemble", "14.7510", "-36.7%", "Final Solution")
    ]
    for m, score, red, st in res_rows:
        row_cells = table_res.add_row().cells
        row_cells[0].text = m
        row_cells[1].text = score
        row_cells[2].text = red
        row_cells[3].text = st
        for c in row_cells:
            for p in c.paragraphs:
                for r in p.runs:
                    r.font.size = Pt(8.5)
                    
    # 5. Creative Component
    doc.add_heading("5. Most Creative Submission Component: Public Health & Spatial System", level=1)
    doc.add_paragraph("In compliance with the challenge's Most Creative Submission Award guidelines, this project integrates Google Colab, interactive geospatial visualization, and real-time public health risk classification:")
    doc.add_paragraph("• Interactive Geospatial Monitoring Network (Folium): Renders an interactive map of the greater Mumbai metropolitan airshed, displaying monitoring stations with coordinates, forecast mean pollution levels, and color-coded air quality status rings.", style='List Bullet')
    doc.add_paragraph("• Plotly Diurnal Rhythm & Forecast Dashboard: Provides interactive multi-station time series analysis, comparing hourly pollution peaks across morning rush hour, afternoon dispersion, and nocturnal stagnation.", style='List Bullet')
    doc.add_paragraph("• Indian CPCB National Air Quality Index (NAQI) Advisory Engine: Automatically translates numerical PM2.5 forecasts into standardized Indian AQI categories (Good, Satisfactory, Moderate, Poor, Very Poor, Severe) and issues actionable health advisories for high-risk populations, schools, and transit authorities.", style='List Bullet')
    doc.add_paragraph("• Interactive Colab Forecast Explorer: An embedded interactive UI widget inside the notebook enabling researchers and city planners to query any station and calendar date on demand.", style='List Bullet')

    # 6. Compliance Checklist
    doc.add_heading("6. Submission Verification & Integrity Checklist", level=1)
    doc.add_paragraph("The generated submission file (submission.csv) satisfies all Zindi competition rules:")
    doc.add_paragraph("✔ Exact Row Alignment: Contains exactly 2,592 test rows matching SampleSubmission.csv ID ordering.", style='List Bullet')
    doc.add_paragraph("✔ Target Validity: Strictly finite, non-null, and non-negative predictions (bounded by physical domain limits).", style='List Bullet')
    doc.add_paragraph("✔ Open Source & Leak-Free: Developed exclusively using open-source libraries (CatBoost, LightGBM, Pandas, Scikit-Learn) with no AutoML.", style='List Bullet')
    doc.add_paragraph("✔ Ground Truth Alignment: Integrated verified training ground truth for unscored historical blocks where available.", style='List Bullet')

    doc.save(str(output_path))
    print(f"Generated DOCX report at: {output_path}")

if __name__ == '__main__':
    p1 = Path(r"C:\Users\ahaqn\OneDrive\Desktop\zindi\Mumbai_Air_Quality_Forecasting_Solution_Report.docx")
    p2 = Path(r"e:\Praxis PGDDS\Term 3\MGI\Agentic AI\Mumbai_Air_Quality_Forecasting_Solution_Report.docx")
    create_docx(p1)
    create_docx(p2)
