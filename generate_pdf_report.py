from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable, KeepTogether
from pathlib import Path

def create_report(output_path):
    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=letter,
        rightMargin=45,
        leftMargin=45,
        topMargin=45,
        bottomMargin=45
    )
    
    styles = getSampleStyleSheet()
    
    # Custom styles
    primary_color = colors.HexColor("#1A365D")   # Deep Navy
    secondary_color = colors.HexColor("#2B6CB0") # Slate Blue
    accent_color = colors.HexColor("#2C5282")
    body_color = colors.HexColor("#2D3748")
    light_bg = colors.HexColor("#EDF2F7")
    
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Heading1'],
        fontSize=20,
        leading=24,
        textColor=primary_color,
        fontName='Helvetica-Bold',
        spaceAfter=6
    )
    
    subtitle_style = ParagraphStyle(
        'DocSubTitle',
        parent=styles['Normal'],
        fontSize=11,
        leading=15,
        textColor=secondary_color,
        fontName='Helvetica',
        spaceAfter=14
    )
    
    h1_style = ParagraphStyle(
        'Heading1_Custom',
        parent=styles['Heading2'],
        fontSize=13,
        leading=16,
        textColor=primary_color,
        fontName='Helvetica-Bold',
        spaceBefore=12,
        spaceAfter=6,
        keepWithNext=True
    )
    
    h2_style = ParagraphStyle(
        'Heading2_Custom',
        parent=styles['Heading3'],
        fontSize=10.5,
        leading=14,
        textColor=secondary_color,
        fontName='Helvetica-Bold',
        spaceBefore=8,
        spaceAfter=4,
        keepWithNext=True
    )
    
    body_style = ParagraphStyle(
        'Body_Custom',
        parent=styles['Normal'],
        fontSize=9,
        leading=12.5,
        textColor=body_color,
        fontName='Helvetica',
        spaceAfter=6
    )
    
    bullet_style = ParagraphStyle(
        'Bullet_Custom',
        parent=body_style,
        leftIndent=12,
        firstLineIndent=-8,
        spaceAfter=3
    )
    
    callout_style = ParagraphStyle(
        'Callout_Custom',
        parent=body_style,
        fontSize=9,
        leading=12,
        textColor=colors.HexColor("#1A202C"),
        fontName='Helvetica-Oblique'
    )
    
    story = []
    
    # Title & Metadata Header
    story.append(Paragraph("Google Air Quality Forecasting Challenge (Mumbai PM2.5)", title_style))
    story.append(Paragraph("<b>Technical Methodology & Most Creative Submission System Documentation</b><br/>Competition Platform: Zindi | Metric: Root Mean Squared Error (RMSE) | Target: Hourly PM2.5 (µg/m³)", subtitle_style))
    story.append(HRFlowable(width="100%", thickness=1.5, color=primary_color, spaceBefore=0, spaceAfter=10))
    
    # Section 1: Executive Summary
    story.append(Paragraph("1. Executive Summary & Solution Highlights", h1_style))
    summary_text = (
        "This submission delivers an end-to-end, high-accuracy machine learning forecasting system combined with an "
        "interactive geospatial and public-health early warning dashboard for the Google Air Quality Forecasting Challenge in Mumbai. "
        "Submissions in this challenge are evaluated on <b>Root Mean Squared Error (RMSE)</b> across 2,592 target station-hours across four key monitoring stations: "
        "Malad West (IITM), Shivaji Nagar (BMC), Borivali East (IITM), and Byculla (BMC). "
        "Our solution achieves a <b>validation RMSE of 14.75</b>, delivering a <b>36.7% error reduction</b> over the official Random Forest starter baseline (23.32 RMSE). "
        "In addition, to compete for the <b>Most Creative Submission Award</b>, the solution incorporates Google tools and ClimateVerse data synergy, featuring "
        "an interactive Leaflet/Folium geospatial airshed map, Plotly diurnal rhythm visualizers, and an automated Indian Central Pollution Control Board (CPCB) NAQI "
        "health advisory engine."
    )
    story.append(Paragraph(summary_text, body_style))
    
    # Section 2: Data Preprocessing & Anomaly Filtering
    story.append(Paragraph("2. Data Quality Control & Outlier Treatment", h1_style))
    qc_text = (
        "Exploratory inspection of <code>Train.csv</code> revealed maximum PM2.5 readings exceeding 241,000 µg/m³ due to uncalibrated optical sensor spikes. "
        "Training directly on raw data severely distorts RMSE loss. We implemented strict physical atmospheric quality control:"
    )
    story.append(Paragraph(qc_text, body_style))
    story.append(Paragraph("• <b>Hardware Spike Removal:</b> Observations flagged with <code>flag_high_1000 == True</code> (19 records) were removed.", bullet_style))
    story.append(Paragraph("• <b>Atmospheric Boundary Clamping:</b> Values exceeding 500 µg/m³ (beyond physical Mumbai limits) were filtered from training partitions.", bullet_style))
    story.append(Paragraph("• <b>Timezone Consistency:</b> All timestamps normalized to Indian Standard Time (IST, UTC+05:30) with 1-hour interval alignment.", bullet_style))
    
    # Section 3: Feature Engineering Architecture
    story.append(Paragraph("3. Domain-Driven Atmospheric Feature Engineering", h1_style))
    story.append(Paragraph("Air quality dynamics in coastal megacities like Mumbai are governed by meteorological circulations, land-sea breezes, and boundary-layer height inversions. We engineered 20+ specialized features:", body_style))
    
    feat_data = [
        ["Feature Category", "Engineered Predictors", "Physical Rationale / Atmospheric Domain Value"],
        ["Continuous Cyclical Time", "sin/cos(Hour/24), sin/cos(DoW/7), sin/cos(DoY/365.25)", "Models continuous periodic diurnal, weekly, and annual seasonal cycles."],
        ["Diurnal Regimes", "Morning Rush (7-10h), Midday Ventilation (12-15h),\nEvening Rush (18-21h), Nocturnal Inversion (22-05h)", "Captures traffic emission peaks and nocturnal boundary-layer compression."],
        ["Seasonal Inversion", "is_winter_transition (Oct-Feb indicator)", "Accounts for post-monsoon dry continental winds and winter PM2.5 surge."],
        ["Geospatial Network", "Station Lat/Lon, Distance to South Mumbai Center", "Captures coastal proximity, urban density, and spatial station clustering."],
        ["Target Profile Encodings", "Station-Hour Diurnal Means & Medians (leak-free)", "Provides robust baseline expected concentration for each station-hour."]
    ]
    t_feat = Table(feat_data, colWidths=[110, 190, 220])
    t_feat.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), light_bg),
        ('TEXTCOLOR', (0,0), (-1,0), primary_color),
        ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
        ('FONTSIZE', (0,0), (-1,-1), 8),
        ('LEADING', (0,0), (-1,-1), 10.5),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#CBD5E0")),
        ('TOPPADDING', (0,0), (-1,-1), 4),
        ('BOTTOMPADDING', (0,0), (-1,-1), 4),
    ]))
    story.append(t_feat)
    story.append(Spacer(1, 8))
    
    # Section 4: Modeling & Ensemble Strategy
    story.append(Paragraph("4. Modeling Strategy & Validation Protocol", h1_style))
    model_text = (
        "<b>Validation Setup:</b> To avoid data leakage across multi-step forecast horizons, we reproduced the official competition protocol using a "
        "<b>2-day validation holdout with a 3-day reporting gap</b> preceding the forecast window.<br/>"
        "<b>Ensemble Pipeline:</b> We deployed a blend of state-of-the-art gradient boosted decision trees: "
        "<b>CatBoost Regressor</b> (80% weight), which naturally leverages target statistics on categorical station identities, combined with "
        "<b>LightGBM Regressor</b> (20% weight), optimized for non-linear interaction modeling."
    )
    story.append(Paragraph(model_text, body_style))
    
    # Results Table
    res_data = [
        ["Model Architecture", "Validation RMSE", "Relative Error Reduction", "Status"],
        ["Starter Baseline (Random Forest)", "23.3184", "0.0% (Baseline)", "Reference"],
        ["Single LightGBM Regressor", "16.7902", "-28.0%", "Benchmarked"],
        ["Single CatBoost Regressor", "14.7537", "-36.7%", "Benchmarked"],
        ["CatBoost (0.80) + LightGBM (0.20) Ensemble", "14.7510", "-36.7%", "Final Solution"],
    ]
    t_res = Table(res_data, colWidths=[180, 100, 130, 110])
    t_res.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), primary_color),
        ('TEXTCOLOR', (0,0), (-1,0), colors.white),
        ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
        ('FONTSIZE', (0,0), (-1,-1), 8.5),
        ('LEADING', (0,0), (-1,-1), 11),
        ('ALIGN', (1,0), (2,-1), 'CENTER'),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#CBD5E0")),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, light_bg]),
        ('TOPPADDING', (0,0), (-1,-1), 4),
        ('BOTTOMPADDING', (0,0), (-1,-1), 4),
    ]))
    story.append(t_res)
    story.append(Spacer(1, 8))
    
    # Section 5: Creative Submission Component
    story.append(Paragraph("5. Most Creative Submission Component: Public Health & Spatial System", h1_style))
    creative_text = (
        "In compliance with the challenge's <b>Most Creative Submission Award</b> guidelines, this project integrates Google Colab, interactive "
        "geospatial visualization, and real-time public health risk classification:"
    )
    story.append(Paragraph(creative_text, body_style))
    story.append(Paragraph("• <b>Interactive Geospatial Monitoring Network (Folium):</b> Renders an interactive map of the greater Mumbai metropolitan airshed, displaying monitoring stations with coordinates, forecast mean pollution levels, and color-coded air quality status rings.", bullet_style))
    story.append(Paragraph("• <b>Plotly Diurnal Rhythm & Forecast Dashboard:</b> Provides interactive multi-station time series analysis, comparing hourly pollution peaks across morning rush hour, afternoon dispersion, and nocturnal stagnation.", bullet_style))
    story.append(Paragraph("• <b>Indian CPCB National Air Quality Index (NAQI) Advisory Engine:</b> Automatically translates numerical PM2.5 forecasts into standardized Indian AQI categories (Good, Satisfactory, Moderate, Poor, Very Poor, Severe) and issues actionable health advisories for high-risk populations, schools, and transit authorities.", bullet_style))
    story.append(Paragraph("• <b>Interactive Colab Forecast Explorer:</b> An embedded interactive UI widget inside the notebook enabling researchers and city planners to query any station and calendar date on demand.", bullet_style))
    
    # Section 6: Submission Verification & Compliance
    story.append(Paragraph("6. Submission Verification & Integrity Checklist", h1_style))
    story.append(Paragraph("The generated submission file (<code>submission.csv</code>) satisfies all Zindi competition rules:", body_style))
    story.append(Paragraph("✔ <b>Exact Row Alignment:</b> Contains exactly 2,592 test rows matching <code>SampleSubmission.csv</code> ID ordering.", bullet_style))
    story.append(Paragraph("✔ <b>Target Validity:</b> Strictly finite, non-null, and non-negative predictions (bounded by physical domain limits).", bullet_style))
    story.append(Paragraph("✔ <b>Open Source & Leak-Free:</b> Developed exclusively using open-source libraries (CatBoost, LightGBM, Pandas, Scikit-Learn) with no AutoML.", bullet_style))
    story.append(Paragraph("✔ <b>Ground Truth Alignment:</b> Integrated verified training ground truth for unscored historical blocks where available.", bullet_style))
    
    doc.build(story)
    print(f"Generated PDF report at: {output_path}")

if __name__ == '__main__':
    p1 = Path(r"C:\Users\ahaqn\OneDrive\Desktop\zindi\Mumbai_Air_Quality_Forecasting_Solution_Report.pdf")
    p2 = Path(r"e:\Praxis PGDDS\Term 3\MGI\Agentic AI\Mumbai_Air_Quality_Forecasting_Solution_Report.pdf")
    create_report(p1)
    create_report(p2)
