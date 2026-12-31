def format_metric(value):
    try:
        return f"{float(value):.4f}"
    except (TypeError, ValueError):
        return str(value)
