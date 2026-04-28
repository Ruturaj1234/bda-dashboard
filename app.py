from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import pickle, numpy as np, os

app = Flask(__name__, static_folder='frontend')
CORS(app)

BASE = os.path.dirname(os.path.abspath(__file__))

# ===================== LOAD =====================
with open(os.path.join(BASE, 'models.pkl'), 'rb') as f:
    mdl = pickle.load(f)

with open(os.path.join(BASE, 'meta.pkl'), 'rb') as f:
    meta = pickle.load(f)

rf_rating = mdl['rf_rating']
dt_rating = mdl['dt_rating']
rf_risk   = mdl['rf_risk']
dt_risk   = mdl['dt_risk']

le_city    = meta['le_city']
le_cuisine = meta['le_cuisine']
le_risk    = meta['le_risk']
metrics    = meta['metrics']

print("✅ Models Loaded (RF + DT)")

# ===================== HELPERS =====================
def rating_label(val):
    if val >= 4.5: return "Excellent"
    if val >= 4.0: return "Very Good"
    if val >= 3.5: return "Good"
    if val >= 3.0: return "Average"
    return "Poor"

def risk_color(label):
    if 'High' in label: return 'high'
    if 'Low' in label: return 'low'
    return 'medium'

# ===================== METRICS =====================
@app.route('/metrics',methods=['GET'])
def get_metrics():
    return jsonify({
        "success": True,
        "metrics": metrics
    })

# ===================== RATING =====================
@app.route('/compare-rating', methods=['POST'])
def compare_rating():
    try:
        data = request.json

        city = data['city']
        cuisine = data['cuisine']

        city_enc = le_city.transform([city])[0] if city in le_city.classes_ else 0
        cuisine_enc = le_cuisine.transform([cuisine])[0] if cuisine in le_cuisine.classes_ else 0

        feat = np.array([[city_enc, cuisine_enc,
            data['avg_cost_for_two'],
            data['has_online_delivery'],
            data['has_table_booking'],
            data['price_range'],
            data['votes'],
            data['is_chain_restaurant']
        ]])

        rf_val = round(float(np.clip(rf_rating.predict(feat)[0], 0, 5)), 1)
        dt_val = round(float(np.clip(dt_rating.predict(feat)[0], 0, 5)), 1)

        return jsonify({
            "success": True,
            "random_forest": {
                "rating": rf_val,
                "label": rating_label(rf_val)
            },
            "decision_tree": {
                "rating": dt_val,
                "label": rating_label(dt_val)
            },
            "difference": round(abs(rf_val - dt_val), 2)
        })

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

# ===================== RISK =====================
@app.route('/compare-risk', methods=['POST'])
def compare_risk():
    try:
        data = request.json

        feat = np.array([[data['monthly_revenue'],
            data['num_employees'],
            data['num_complaints'],
            data['competitor_count'],
            data['avg_delivery_time'],
            data['is_open_weekend'],
            data['marketing_budget'],
            data['seating_capacity'],
            data['years_in_business'],
            data['is_chain_restaurant']
        ]])

        rf_pred = rf_risk.predict(feat)[0]
        dt_pred = dt_risk.predict(feat)[0]

        rf_label = le_risk.inverse_transform([rf_pred])[0]
        dt_label = le_risk.inverse_transform([dt_pred])[0]

        rf_conf = round(max(rf_risk.predict_proba(feat)[0]) * 100, 1)
        dt_conf = round(max(dt_risk.predict_proba(feat)[0]) * 100, 1)

        return jsonify({
            "success": True,
            "random_forest": {
                "risk_level": rf_label,
                "confidence": rf_conf,
                "color": risk_color(rf_label)
            },
            "decision_tree": {
                "risk_level": dt_label,
                "confidence": dt_conf,
                "color": risk_color(dt_label)
            },
            "agreement": rf_label == dt_label
        })

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

# ===================== FRONTEND =====================
@app.route('/')
def home():
    return app.send_static_file('index.html')

# ===================== RUN =====================
if __name__ == '__main__':
    print("🚀 Server → http://localhost:5000")
    app.run(debug=True)