#!/usr/bin/env python3
# test_enhanced.py - Test the enhanced multi-metric app

import requests
import json

def test_enhanced_api():
    """Test the enhanced multi-metric API"""
    url = "http://localhost:5000/api/predict"
    
    test_arguments = [
        {
            "text": "This is stupid and makes no sense.",
            "expected": "Should score low across all metrics"
        },
        {
            "text": "Social media has both positive and negative effects on society.",
            "expected": "Should have moderate scores with varying metrics"
        },
        {
            "text": "Universal healthcare should be implemented because extensive research demonstrates it reduces overall healthcare costs through preventive care, eliminates medical bankruptcies affecting 500,000 Americans annually, provides superior health outcomes as evidenced by lower infant mortality rates in countries like Canada and Germany, and ensures healthcare access as a fundamental human right while creating economic benefits through reduced administrative overhead and increased worker mobility.",
            "expected": "Should score high across multiple quality dimensions"
        }
    ]
    
    print("🧪 Testing Enhanced Multi-Metric Quality Analysis")
    print("=" * 70)
    
    for i, test_case in enumerate(test_arguments, 1):
        try:
            response = requests.post(url, json={'argument': test_case['text']})
            if response.status_code == 200:
                result = response.json()
                scores = result['scores']
                categories = result['categories']
                
                print(f"\n{i}. Test Case: {test_case['expected']}")
                print(f"   Text: {test_case['text'][:80]}{'...' if len(test_case['text']) > 80 else ''}")
                print(f"\n   📊 Quality Scores (1-10 scale):")
                print(f"   {'Metric':<20} | {'Score':<6} | Category")
                print(f"   {'-'*45}")
                
                # Show Combined Quality first (primary metric)
                main_score = scores['Combined Quality']
                main_cat = categories['Combined Quality']
                print(f"   🎯 {'Combined Quality':<15} | {main_score:<6.1f} | {main_cat} (PRIMARY)")
                
                # Show other metrics
                for metric, score in scores.items():
                    if metric != 'Combined Quality':
                        category = categories[metric]
                        icon = "🔍" if metric == "Relevance" else "🧠" if metric == "Logical Quality" else "🎭" if metric == "Rhetorical Quality" else "💬" if metric == "Dialectical Quality" else "📝"
                        print(f"   {icon} {metric:<15} | {score:<6.1f} | {category}")
                
                print(f"   ✅ SUCCESS")
            else:
                print(f"\n{i}. ❌ ERROR: HTTP {response.status_code}")
        except Exception as e:
            print(f"\n{i}. ❌ EXCEPTION: {e}")
    
    print(f"\n🎯 Enhanced testing completed!")
    print(f"📊 The app now provides comprehensive multi-dimensional analysis!")

if __name__ == "__main__":
    test_enhanced_api()
