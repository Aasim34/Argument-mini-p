# src/app_enhanced.py - Enhanced Argument Quality Analyzer with Multiple Metrics

from flask import Flask, request, render_template_string, jsonify
import joblib
import numpy as np
from pathlib import Path
import re

# Configuration
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

app = Flask(__name__)

# Load enhanced models
print("Loading enhanced models...")
try:
    vectorizer = joblib.load(MODEL_DIR / "tfidf_vectorizer_enhanced.joblib")
    model = joblib.load(MODEL_DIR / "enhanced_quality_model.joblib")
    metadata = joblib.load(MODEL_DIR / "quality_metrics_metadata.joblib")
    print("✅ Enhanced models loaded successfully!")
except FileNotFoundError as e:
    print(f"❌ Error: {e}")
    print("Run 'python src/train_enhanced.py' first to train the enhanced models.")
    exit(1)

def predict_all_qualities(text):
    """Predict all quality metrics for argument"""
    cleaned = re.sub(r'\s+', ' ', str(text).strip())
    features = vectorizer.transform([cleaned])
    predictions = model.predict(features)[0]
    
    # Ensure all predictions are in 1-10 range
    predictions = np.clip(predictions, 1.0, 10.0)
    
    # Map to metric names
    quality_scores = {}
    for i, metric in enumerate(metadata['quality_metrics']):
        quality_scores[metric] = float(predictions[i])
    
    return quality_scores

def get_quality_info(score):
    """Get quality category and color based on score"""
    if score >= 8:
        return "Excellent", "success", "🌟"
    elif score >= 6:
        return "Good", "primary", "✅"
    elif score >= 4:
        return "Fair", "warning", "⚖️"
    elif score >= 2:
        return "Poor", "danger", "⚠️"
    else:
        return "Very Poor", "dark", "❌"

def get_metric_description(metric):
    """Get description for each quality metric"""
    descriptions = {
        'Combined Quality': 'Overall argument quality combining all aspects',
        'Relevance': 'How relevant the argument is to the topic',
        'Logical Quality': 'Logical consistency and reasoning structure',
        'Rhetorical Quality': 'Persuasive language and presentation style',
        'Dialectical Quality': 'Consideration of counterarguments and discourse',
        'Text Length': 'Argument length and development adequacy'
    }
    return descriptions.get(metric, 'Quality metric')

# Enhanced HTML Template
HTML = '''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>🎯 Advanced Argument Quality Analyzer</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
    <link href="https://cdn.jsdelivr.net/npm/bootstrap-icons@1.10.0/font/bootstrap-icons.css" rel="stylesheet">
    <style>
        body { 
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
            min-height: 100vh; 
            padding: 20px; 
        }
        .main-card { 
            background: rgba(255, 255, 255, 0.95); 
            border-radius: 20px; 
            box-shadow: 0 10px 30px rgba(0,0,0,0.2); 
            backdrop-filter: blur(10px);
        }
        .header { 
            background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%); 
            color: white; 
            padding: 40px 30px; 
            border-radius: 20px 20px 0 0; 
            text-align: center;
        }
        .header h1 { font-size: 2.5rem; font-weight: bold; margin-bottom: 10px; }
        .content { padding: 40px; }
        .form-control { 
            border-radius: 12px; 
            padding: 15px; 
            border: 2px solid #e9ecef;
            transition: border-color 0.3s ease;
        }
        .form-control:focus {
            border-color: #4facfe;
            box-shadow: 0 0 0 0.25rem rgba(79, 172, 254, 0.25);
        }
        .btn-analyze { 
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
            border: none; 
            padding: 15px 40px; 
            border-radius: 30px; 
            font-weight: 600; 
            font-size: 1.1rem;
            transition: transform 0.2s ease;
        }
        .btn-analyze:hover { 
            transform: translateY(-2px); 
            box-shadow: 0 5px 15px rgba(0,0,0,0.2); 
        }
        .example { 
            background: #e3f2fd; 
            padding: 20px; 
            border-radius: 12px; 
            margin-top: 15px; 
            border-left: 4px solid #2196f3;
        }
        .results { 
            background: linear-gradient(135deg, #f8f9fa 0%, #e9ecef 100%); 
            padding: 30px; 
            border-radius: 15px; 
            margin-top: 30px; 
        }
        .main-score { 
            text-align: center; 
            margin-bottom: 40px; 
            padding: 30px;
            background: white;
            border-radius: 15px;
            box-shadow: 0 5px 15px rgba(0,0,0,0.1);
        }
        .main-score-circle { 
            width: 150px; 
            height: 150px; 
            border-radius: 50%; 
            display: flex; 
            align-items: center; 
            justify-content: center; 
            margin: 0 auto 20px; 
            font-size: 3rem; 
            font-weight: bold; 
            position: relative;
            box-shadow: 0 10px 20px rgba(0,0,0,0.1);
        }
        .metric-card { 
            background: white; 
            padding: 20px; 
            border-radius: 12px; 
            margin-bottom: 15px;
            box-shadow: 0 3px 10px rgba(0,0,0,0.1);
            transition: transform 0.2s ease;
        }
        .metric-card:hover {
            transform: translateY(-2px);
        }
        .metric-score { 
            font-size: 1.8rem; 
            font-weight: bold; 
            margin-right: 10px; 
        }
        .metric-bar { 
            height: 12px; 
            background: #e9ecef; 
            border-radius: 6px; 
            overflow: hidden;
            margin: 10px 0;
        }
        .metric-fill { 
            height: 100%; 
            border-radius: 6px; 
            transition: width 0.5s ease;
        }
        .metric-description {
            font-size: 0.9rem;
            color: #6c757d;
            margin-top: 5px;
        }
        .overall-summary {
            background: linear-gradient(135deg, #28a745 0%, #20c997 100%);
            color: white;
            padding: 25px;
            border-radius: 15px;
            margin-bottom: 30px;
            text-align: center;
        }
        .performance-badge {
            position: absolute;
            top: -10px;
            right: -10px;
            background: white;
            border-radius: 50%;
            width: 40px;
            height: 40px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 1.2rem;
            box-shadow: 0 2px 8px rgba(0,0,0,0.2);
        }
    </style>
</head>
<body>
    <div class="container-fluid">
        <div class="row justify-content-center">
            <div class="col-xl-10 col-lg-11">
                <div class="main-card">
                    
                    <!-- Header -->
                    <div class="header">
                        <h1><i class="bi bi-bullseye"></i> Advanced Argument Quality Analyzer</h1>
                        <p class="mb-0 fs-5">Comprehensive AI-powered quality assessment across multiple dimensions</p>
                    </div>
                    
                    <!-- Main Content -->
                    <div class="content">
                        
                        <!-- Input Form -->
                        <form method="POST">
                            <div class="mb-4">
                                <label class="form-label h4 mb-3">
                                    <i class="bi bi-pencil-square"></i> Enter your argument:
                                </label>
                                <textarea name="argument" class="form-control" rows="8" 
                                    placeholder="Enter your argument here for comprehensive quality analysis..." required>{{ argument or '' }}</textarea>
                                
                                <div class="example">
                                    <h6><i class="bi bi-lightbulb"></i> <strong>Example Argument:</strong></h6>
                                    <p class="mb-0">"Universal healthcare should be implemented because extensive research demonstrates it reduces overall healthcare costs through preventive care, eliminates medical bankruptcies affecting 500,000 Americans annually, provides superior health outcomes as evidenced by lower infant mortality rates in countries like Canada and Germany, and ensures healthcare access as a fundamental human right while creating economic benefits through reduced administrative overhead and increased worker mobility."</p>
                                </div>
                            </div>
                            
                            <div class="text-center">
                                <button type="submit" class="btn btn-analyze btn-primary btn-lg">
                                    <i class="bi bi-graph-up"></i> Analyze Argument Quality
                                </button>
                            </div>
                        </form>
                        
                        <!-- Results -->
                        {% if scores %}
                        <div class="results">
                            
                            <!-- Overall Summary -->
                            <div class="overall-summary">
                                <h3><i class="bi bi-award"></i> Quality Assessment Summary</h3>
                                <p class="mb-0 fs-5">Your argument scored <strong>{{ "%.1f"|format(scores['Combined Quality']) }}/10</strong> overall with detailed breakdown below</p>
                            </div>
                            
                            <!-- Main Quality Score (Highlighted) -->
                            <div class="main-score">
                                <div class="main-score-circle bg-{{ main_color }} text-white">
                                    {{ "%.1f"|format(scores['Combined Quality']) }}
                                    <div class="performance-badge">
                                        {{ main_icon }}
                                    </div>
                                </div>
                                <h3 class="text-{{ main_color }}">{{ main_category }} Overall Quality</h3>
                                <p class="text-muted">Primary quality assessment based on all factors</p>
                            </div>
                            
                            <!-- Individual Metrics -->
                            <div class="row">
                                {% for metric, score in scores.items() %}
                                {% if metric != 'Combined Quality' %}
                                {% set info = metric_info[metric] %}
                                <div class="col-lg-6 mb-3">
                                    <div class="metric-card">
                                        <div class="d-flex align-items-center justify-content-between mb-2">
                                            <div class="d-flex align-items-center">
                                                <span class="metric-score text-{{ info.color }}">{{ info.icon }}</span>
                                                <div>
                                                    <h6 class="mb-0">{{ metric }}</h6>
                                                    <div class="metric-description">{{ info.description }}</div>
                                                </div>
                                            </div>
                                            <span class="metric-score text-{{ info.color }}">{{ "%.1f"|format(score) }}/10</span>
                                        </div>
                                        <div class="metric-bar">
                                            <div class="metric-fill bg-{{ info.color }}" style="width: {{ score * 10 }}%"></div>
                                        </div>
                                        <small class="text-{{ info.color }}">{{ info.category }}</small>
                                    </div>
                                </div>
                                {% endif %}
                                {% endfor %}
                            </div>
                            
                        </div>
                        {% endif %}
                        
                        {% if error %}
                        <div class="alert alert-danger mt-4">
                            <i class="bi bi-exclamation-triangle"></i> <strong>Error:</strong> {{ error }}
                        </div>
                        {% endif %}
                        
                    </div>
                    
                    <!-- Footer -->
                    <div class="text-center p-4 border-top bg-light">
                        <div class="row text-center">
                            <div class="col-md-4">
                                <strong><i class="bi bi-cpu"></i> AI Powered</strong><br>
                                <small class="text-muted">Multi-output ML model</small>
                            </div>
                            <div class="col-md-4">
                                <strong><i class="bi bi-graph-up"></i> High Accuracy</strong><br>
                                <small class="text-muted">63.8% within ±1.5 points</small>
                            </div>
                            <div class="col-md-4">
                                <strong><i class="bi bi-speedometer2"></i> MAE: 1.35</strong><br>
                                <small class="text-muted">Mean Absolute Error</small>
                            </div>
                        </div>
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
            # Get all quality scores
            scores = predict_all_qualities(argument)
            
            # Round scores for display
            for metric in scores:
                scores[metric] = round(scores[metric], 1)
            
            # Get main quality info (Combined Quality is primary)
            main_score = scores['Combined Quality']
            main_category, main_color, main_icon = get_quality_info(main_score)
            
            # Get info for all metrics
            metric_info = {}
            for metric, score in scores.items():
                if metric != 'Combined Quality':
                    category, color, icon = get_quality_info(score)
                    metric_info[metric] = {
                        'category': category,
                        'color': color,
                        'icon': icon,
                        'description': get_metric_description(metric)
                    }
            
            return render_template_string(HTML,
                argument=argument,
                scores=scores,
                main_category=main_category,
                main_color=main_color,
                main_icon=main_icon,
                metric_info=metric_info
            )
            
        except Exception as e:
            return render_template_string(HTML, error=f"Error: {e}")
    
    return render_template_string(HTML)

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """Enhanced API endpoint for all quality predictions"""
    try:
        data = request.get_json()
        if not data or 'argument' not in data:
            return jsonify({'error': 'Missing argument'}), 400
        
        scores = predict_all_qualities(data['argument'])
        
        # Round scores and add categories
        result = {
            'scores': {metric: round(score, 2) for metric, score in scores.items()},
            'categories': {},
            'overall_performance': metadata['overall_performance']
        }
        
        for metric, score in scores.items():
            category, _, _ = get_quality_info(score)
            result['categories'][metric] = category
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print("🚀 Starting Advanced Argument Quality Analyzer...")
    print("📊 Multi-metric analysis ready!")
    print("🌐 Visit: http://localhost:5000")
    print("-" * 50)
    app.run(debug=False, host='127.0.0.1', port=5000)
