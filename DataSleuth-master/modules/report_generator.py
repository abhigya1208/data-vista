from io import BytesIO
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet

def create_pdf_report(project_name, profile, recommendations, anomaly_count=0):
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=40, leftMargin=40, topMargin=40, bottomMargin=40)
    styles = getSampleStyleSheet()
    story = [
        Paragraph("DataSleuth – Dataset Investigation Report", styles["Title"]),
        Spacer(1, 10),
        Paragraph(f"Project: {project_name}", styles["Heading2"]),
        Spacer(1, 8),
        Paragraph("Dataset Summary", styles["Heading2"]),
    ]
    rows = [
        ["Metric", "Value"],
        ["Rows", str(profile["rows"])],
        ["Columns", str(profile["columns"])],
        ["Missing cells", str(profile["missing_cells"])],
        ["Missing percentage", f'{profile["missing_pct"]}%'],
        ["Duplicate rows", str(profile["duplicate_rows"])],
        ["Potential anomalies flagged", str(anomaly_count)],
        ["Heuristic quality score", f'{profile["quality_score"]}/100'],
    ]
    table = Table(rows, colWidths=[230, 220])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#23395B")),
        ("TEXTCOLOR", (0,0), (-1,0), colors.white),
        ("GRID", (0,0), (-1,-1), 0.4, colors.grey),
        ("PADDING", (0,0), (-1,-1), 7),
    ]))
    story.extend([table, Spacer(1, 14), Paragraph("Findings and Recommendations", styles["Heading2"])])
    for i, rec in enumerate(recommendations, 1):
        story.append(Paragraph(f"{i}. [{rec['severity']}] {rec['finding']}", styles["BodyText"]))
        story.append(Paragraph(f"Recommended action: {rec['action']}", styles["BodyText"]))
        story.append(Spacer(1, 7))
    story.append(Spacer(1, 10))
    story.append(Paragraph("Note: Automated findings are screening signals, not definitive proof of data errors, leakage or bias. Validate conclusions using domain knowledge.", styles["Italic"]))
    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()
