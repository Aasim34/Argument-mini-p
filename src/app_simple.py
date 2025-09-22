# src/app.py - Simple and Clean Argument Quality Analyzer

from flask import Flask, request, render_template_string, jsonify
import joblib
import numpy as np
from pathlib import Path
import re

# Configuration
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

app = Flask(__name__)

# Load models
print("Loading models...")
try:
    vectorizer = joblib.load(MODEL_DIR / "tfidf_vectorizer.joblib")
    model = joblib.load(MODEL_DIR / "quality_regression_model.joblib")
    print("✅ Models loaded successfully!")
except FileNotFoundError as e:
    print(f"❌ Error: {e}")
    exit(1)

def predict_quality(text):
    """Predict argument quality (1-10 scale)"""
    cleaned = re.sub(r'\s+', ' ', str(text).strip())
    features = vectorizer.transform([cleaned])
    score = model.predict(features)[0]
    return max(1.0, min(10.0, float(score)))

def get_feedback(score):
    """Get feedback based on score"""
    if score >= 8:
        return "Excellent", "success", "🌟 Outstanding argument with strong evidence and clear logic!"
    elif score >= 6:
        return "Good", "primary", "✅ Solid argument with good reasoning. Consider adding more evidence."
    elif score >= 4:
        return "Fair", "warning", "⚖️ Decent argument but needs stronger evidence and clearer structure."
    elif score >= 2:
        return "Poor", "danger", "⚠️ Weak argument. Focus on better evidence and logical connections."
    else:
        return "Very Poor", "dark", "❌ Very weak argument. Needs major improvements in logic and evidence."

# Simple HTML Template
HTML = '''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>🎯 Argument Quality Analyzer</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
    <style>
        body { background: #f8f9fa; padding: 20px; }
        .main-card { background: white; border-radius: 15px; box-shadow: 0 4px 6px rgba(0,0,0,0.1); }
        .header { background: linear-gradient(135deg, #007bff, #0056b3); color: white; padding: 30px; border-radius: 15px 15px 0 0; }
        .content { padding: 30px; }
        .form-control { border-radius: 8px; padding: 12px; }
        .btn-analyze { background: #007bff; border: none; padding: 12px 30px; border-radius: 25px; font-weight: 600; }
        .btn-analyze:hover { background: #0056b3; transform: translateY(-1px); }
        .score-display { text-align: center; margin: 30px 0; }
        .score-circle { width: 120px; height: 120px; border-radius: 50%; display: flex; align-items: center; justify-content: center; margin: 0 auto 20px; font-size: 2rem; font-weight: bold; }
        .example { background: #e3f2fd; padding: 15px; border-radius: 8px; margin-top: 10px; font-size: 0.9em; }
        .results { background: #f8f9fa; padding: 25px; border-radius: 10px; margin-top: 20px; }
    </style>
</head>
<body>
    <div class="container">
        <div class="row justify-content-center">
            <div class="col-lg-8">
                <div class="main-card">
                    
                    <!-- Header -->
                    <div class="header text-center">
                        <h1>🎯 Argument Quality Analyzer</h1>
                        <p class="mb-0">Get AI-powered quality assessment on a 1-10 scale</p>
                    </div>
                    
                    <!-- Main Content -->
                    <div class="content">
                        
                        <!-- Input Form -->
                        <form method="POST">
                            <div class="mb-4">
                                <label class="form-label h5">Enter your argument:</label>
                                <textarea name="argument" class="form-control" rows="6" 
                                    placeholder="Type your argument here..." required>{{ argument or '' }}</textarea>
                                
                                <div class="example">
                                    <strong>Example:</strong> "Climate change is urgent because scientific data shows rising temperatures, melting glaciers, and extreme weather events that threaten ecosystems and human society."
                                </div>
                            </div>
                            
                            <div class="text-center">
                                <button type="submit" class="btn btn-analyze btn-primary btn-lg">
                                    📊 Analyze Quality
                                </button>
                            </div>
                        </form>
                        
                        <!-- Results -->
                        {% if score %}
                        <div class="results">
                            <h4 class="text-center mb-4">📊 Analysis Results</h4>
                            
                            <div class="score-display">
                                <div class="score-circle bg-{{ color }} text-white">
                                    {{ score }}/10
                                </div>
                                <h5 class="text-{{ color }}">{{ category }} Quality</h5>
                            </div>
                            
                            <div class="alert alert-{{ color }} text-center">
                                {{ feedback }}
                            </div>
                            
                            <!-- Progress bar -->
                            <div class="mt-4">
                                <div class="progress" style="height: 20px;">
                                    <div class="progress-bar bg-{{ color }}" style="width: {{ score * 10 }}%">
                                        {{ score }}/10
                                    </div>
                                </div>
                                <div class="d-flex justify-content-between mt-2 small text-muted">
                                    <span>1 - Very Poor</span>
                                    <span>5 - Fair</span>
                                    <span>10 - Excellent</span>
                                </div>
                            </div>
                        </div>
                        {% endif %}
                        
                        {% if error %}
                        <div class="alert alert-danger mt-4">{{ error }}</div>
                        {% endif %}
                        
                    </div>
                    
                    <!-- Footer -->
                    <div class="text-center p-3 text-muted border-top">
                        🤖 Powered by AI • Accuracy: 80%+ within ±2 points • MAE: 1.33
                    </div>
                    
                </div>
            </div>
        </div>
    </div>
</body>
</html>'''

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        argument = request.form.get('argument', '').strip()
        
        if not argument:
            return render_template_string(HTML, error="Please enter an argument to analyze.")
        
        try:
            score = predict_quality(argument)
            score = round(score, 1)
            category, color, feedback = get_feedback(score)
            
            return render_template_string(HTML, 
                argument=argument,
                score=score,
                category=category,
                color=color,
                feedback=feedback
            )
        except Exception as e:
            return render_template_string(HTML, error=f"Error: {e}")
    
    return render_template_string(HTML)

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API endpoint for predictions"""
    try:
        data = request.get_json()
        if not data or 'argument' not in data:
            return jsonify({'error': 'Missing argument'}), 400
        
        score = predict_quality(data['argument'])
        category, _, feedback = get_feedback(score)
        
        return jsonify({
            'score': round(score, 2),
            'category': category,
            'feedback': feedback
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print("🚀 Starting Argument Quality Analyzer...")
    print("🌐 Visit: http://localhost:5000")
    print("-" * 40)
    app.run(debug=False, host='127.0.0.1', port=5000)
