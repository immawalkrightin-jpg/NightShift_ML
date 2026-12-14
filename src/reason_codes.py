"""Turns SHAP values into short operator messages."""
NAMES = {"volt": "voltage", "rotate": "rotation speed", "pressure": "pressure", "vibration": "vibration"}

def group_of(feature):
    head = feature.split("_")[0]
    if head in NAMES: return NAMES[head]
    if feature.startswith("error"): return f"recent {feature}"
    if feature.startswith("days_since_"): return f"time since {feature.rsplit('_', 1)[1]} replacement"
    return "machine model" if feature.startswith("model") else "machine age"

def reasons(features, shap_row, top=3):
    totals = {}
    for name, value in zip(features, shap_row):
        totals[group_of(name)] = totals.get(group_of(name), 0.0) + float(value)
    ranked = sorted(totals.items(), key=lambda kv: -abs(kv[1]))[:top]
    return [f"{g[0].upper() + g[1:]} {'raised' if v > 0 else 'lowered'} the risk score." for g, v in ranked]
