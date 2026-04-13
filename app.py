from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
import pickle
import os
import io

app = Flask(__name__)
# Enable CORS for all routes (to allow the frontend to access the API)
CORS(app)

# Load the trained model and scaler
model_path = os.path.join(os.path.dirname(__file__), 'model.pkl')
scaler_path = os.path.join(os.path.dirname(__file__), 'scaler.pkl')

try:
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    with open(scaler_path, 'rb') as f:
        scaler = pickle.load(f)
    print("Model and scaler loaded successfully.")
except FileNotFoundError:
    print("Warning: Model or scaler not found. Please run train_model.py first.")
    model, scaler = None, None

def map_protocol(protocol_str):
    """Map protocol string to integer used during training"""
    protocol_str = str(protocol_str).lower().strip()
    if protocol_str == 'tcp':
        return 0
    elif protocol_str == 'udp':
        return 1
    elif protocol_str == 'icmp':
        return 2
    else:
        return 0  # Default to tcp if unknown

def preprocess_data(df):
    """
    Apply any needed preprocessing to the DataFrame.
    Maps string protocols to integers if necessary.
    """
    df_processed = df.copy()
    if 'protocol_type' in df_processed.columns and df_processed['protocol_type'].dtype == object:
        df_processed['protocol_type'] = df_processed['protocol_type'].apply(map_protocol)
    
    # Ensure columns match training data order
    features = ['duration', 'protocol_type', 'src_bytes', 'dst_bytes']
    for feature in features:
        if feature not in df_processed.columns:
            df_processed[feature] = 0.0 # Default value if missing
            
    return df_processed[features]

def make_prediction(df):
    if model is None or scaler is None:
        raise ValueError("Model or scaler not loaded.")
        
    X_processed = preprocess_data(df)
    X_scaled = scaler.transform(X_processed)
    
    predictions = model.predict(X_scaled)
    # Get probabilities to calculate confidence
    probabilities = model.predict_proba(X_scaled)
    
    results = []
    for i, pred in enumerate(predictions):
        confidence = float(np.max(probabilities[i])) * 100
        classification = "Attack" if pred == 1 else "Normal"
        results.append({
            "prediction": classification,
            "confidence": round(confidence, 2)
        })
    return results

@app.route('/predict', methods=['POST'])
def predict_manual():
    try:
        data = request.json
        if not data:
            return jsonify({"error": "No JSON data provided"}), 400
        
        # Convert single item to DataFrame
        df = pd.DataFrame([data])
        
        results = make_prediction(df)
        
        if results:
            return jsonify({
                "success": True,
                "result": results[0]
            })
        else:
            return jsonify({"error": "Prediction failed"}), 500
            
    except Exception as e:
        print(f"Error during prediction: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/upload', methods=['POST'])
def predict_upload():
    try:
        if 'file' not in request.files:
            return jsonify({"error": "No file part"}), 400
            
        file = request.files['file']
        if file.filename == '':
            return jsonify({"error": "No selected file"}), 400
            
        if file and file.filename.endswith('.csv'):
            stream = io.StringIO(file.stream.read().decode("UTF8"), newline=None)
            df = pd.read_csv(stream)
            
            results = make_prediction(df)
            
            summary = {
                "total_records": len(results),
                "normal_count": sum(1 for r in results if r['prediction'] == 'Normal'),
                "attack_count": sum(1 for r in results if r['prediction'] == 'Attack')
            }
            
            return jsonify({
                "success": True,
                "summary": summary,
                "results": results[:50] # Limit to top 50 for frontend rendering efficiency
            })
        else:
            return jsonify({"error": "Invalid file type. Please upload a CSV."}), 400
            
    except Exception as e:
        print(f"Error processing upload: {e}")
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)
