"""
Test script for the House Price Prediction API
"""

import requests
import json
import time

# API base URL
BASE_URL = "http://localhost:8000"

def print_separator():
    print("="*60)

def test_api():
    """Test all API endpoints"""
    
    print_separator()
    print("🚀 Testing House Price Prediction API")
    print_separator()
    
    # Wait a bit for server to start
    print("⏳ Waiting 2 seconds for server readiness...")
    time.sleep(2)
    
    test_cases = [
        # (test_name, method, endpoint, data, expected_status)
        ("Root endpoint", "GET", "/", None, 200),
        ("Health check", "GET", "/health", None, 200),
        ("Features info", "GET", "/features", None, 200),
    ]
    
    # Test GET endpoints
    for test_name, method, endpoint, data, expected_status in test_cases:
        print(f"\n📡 Testing: {test_name}")
        print(f"   Endpoint: {method} {endpoint}")
        
        try:
            if method == "GET":
                response = requests.get(f"{BASE_URL}{endpoint}", timeout=5)
            elif method == "POST":
                response = requests.post(f"{BASE_URL}{endpoint}", json=data, timeout=5)
            
            print(f"   Status: {response.status_code} {'✅' if response.status_code == expected_status else '❌'}")
            
            if response.status_code == expected_status:
                try:
                    result = response.json()
                    print(f"   Response: {json.dumps(result, indent=2)[:200]}...")
                except:
                    print(f"   Response: {response.text[:100]}")
            else:
                print(f"   Error: {response.text}")
                
        except requests.exceptions.ConnectionError:
            print(f"   ❌ Connection Error: Is the server running at {BASE_URL}?")
            print(f"   Run: uvicorn main:app --reload")
            return False
        except Exception as e:
            print(f"   ❌ Unexpected Error: {e}")
    
    # Test prediction endpoint with multiple test cases
    print("\n" + "="*60)
    print("🧪 Testing Prediction Endpoint with Various Inputs")
    print("="*60)
    
    test_houses = [
        {
            "name": "Standard Family Home",
            "data": {
                "area_sqft": 2000,
                "bedrooms": 3,
                "bathrooms": 2,
                "year_built": 2010,
                "location_score": 7.5,
                "has_garage": 1,
                "has_garden": 1
            }
        },
        {
            "name": "Small Apartment",
            "data": {
                "area_sqft": 800,
                "bedrooms": 1,
                "bathrooms": 1,
                "year_built": 1995,
                "location_score": 6.0,
                "has_garage": 0,
                "has_garden": 0
            }
        },
        {
            "name": "Luxury Villa",
            "data": {
                "area_sqft": 4500,
                "bedrooms": 5,
                "bathrooms": 4,
                "year_built": 2020,
                "location_score": 9.5,
                "has_garage": 1,
                "has_garden": 1
            }
        },
        {
            "name": "Old Townhouse",
            "data": {
                "area_sqft": 1500,
                "bedrooms": 2,
                "bathrooms": 1,
                "year_built": 1975,
                "location_score": 8.0,  # Good location but old
                "has_garage": 0,
                "has_garden": 1
            }
        }
    ]
    
    for house in test_houses:
        print(f"\n🏠 Testing: {house['name']}")
        print(f"   Features: Area={house['data']['area_sqft']}sqft, "
              f"{house['data']['bedrooms']}BR/{house['data']['bathrooms']}BA, "
              f"Built {house['data']['year_built']}, "
              f"Location {house['data']['location_score']}/10")
        
        try:
            response = requests.post(
                f"{BASE_URL}/predict",
                json=house['data'],
                headers={"Content-Type": "application/json"},
                timeout=10
            )
            
            if response.status_code == 200:
                result = response.json()
                price = result.get('predicted_price', 0)
                formatted = result.get('price_formatted', '$0')
                
                print(f"   ✅ Prediction Successful!")
                print(f"   Predicted Price: {formatted}")
                print(f"   Price per sqft: ${price/house['data']['area_sqft']:,.2f}")
                
                # Show features used
                print(f"   Features considered: {len(result.get('features_used', []))}")
                
            elif response.status_code == 422:
                print(f"   ⚠️ Validation Error (check input constraints)")
                error_data = response.json()
                if 'detail' in error_data:
                    for err in error_data['detail']:
                        print(f"     - {err.get('loc', [''])[-1]}: {err.get('msg')}")
            else:
                print(f"   ❌ Error {response.status_code}: {response.text[:100]}")
                
        except Exception as e:
            print(f"   ❌ Request Failed: {e}")
    
    # Test error cases
    print("\n" + "="*60)
    print("⚠️ Testing Error Cases")
    print("="*60)
    
    error_cases = [
        {
            "name": "Invalid year (future)",
            "data": {
                "area_sqft": 2000,
                "bedrooms": 3,
                "bathrooms": 2,
                "year_built": 2030,  # Invalid: future year
                "location_score": 7.5,
                "has_garage": 1,
                "has_garden": 1
            }
        },
        {
            "name": "Missing required field",
            "data": {
                "area_sqft": 2000,
                "bedrooms": 3,
                # Missing bathrooms
                "year_built": 2010,
                "location_score": 7.5,
                "has_garage": 1,
                "has_garden": 1
            }
        },
        {
            "name": "Out of range location score",
            "data": {
                "area_sqft": 2000,
                "bedrooms": 3,
                "bathrooms": 2,
                "year_built": 2010,
                "location_score": 15.0,  # Invalid: > 10
                "has_garage": 1,
                "has_garden": 1
            }
        }
    ]
    
    for i, error_case in enumerate(error_cases):
        print(f"\n{i+1}. Testing: {error_case['name']}")
        
        try:
            response = requests.post(
                f"{BASE_URL}/predict",
                json=error_case['data'],
                headers={"Content-Type": "application/json"},
                timeout=5
            )
            
            if response.status_code == 422:
                print(f"   ✅ Correctly rejected with validation error")
            else:
                print(f"   ⚠️ Unexpected status: {response.status_code}")
                
        except Exception as e:
            print(f"   ❌ Request Failed: {e}")
    
    print("\n" + "="*60)
    print("📊 API Test Summary")
    print("="*60)
    print("🎯 To use the API manually:")
    print(f"   1. Start server: uvicorn main:app --reload")
    print(f"   2. Test endpoint: curl -X POST {BASE_URL}/predict \\")
    print('       -H "Content-Type: application/json" \\')
    print('       -d \'{"area_sqft": 2000, "bedrooms": 3, "bathrooms": 2,')
    print('             "year_built": 2010, "location_score": 7.5,')
    print('             "has_garage": 1, "has_garden": 1}\'')
    print("\n   3. Open frontend: Open index.html in browser")
    print("="*60)
    
    return True

def quick_test():
    """Quick test if server is running"""
    try:
        response = requests.get(f"{BASE_URL}/health", timeout=2)
        if response.status_code == 200:
            print("✅ Server is running!")
            data = response.json()
            print(f"   Model loaded: {data.get('model_loaded', False)}")
            print(f"   Scaler loaded: {data.get('scaler_loaded', False)}")
            return True
        else:
            print(f"❌ Server returned status {response.status_code}")
            return False
    except requests.exceptions.ConnectionError:
        print("❌ Server is not running")
        print("💡 Start it with: uvicorn main:app --reload")
        return False
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

if __name__ == "__main__":
    print("🏠 House Price Prediction API Tester")
    print("This script tests the FastAPI backend endpoints")
    print()
    
    # First, check if server is running
    if quick_test():
        # If running, run full test suite
        run_full = input("Run full test suite? (y/n): ").lower().strip()
        if run_full == 'y':
            test_api()
        else:
            print("Running quick test only...")
    else:
        print("\nStarting server automatically...")
        import subprocess
        import sys
        import threading
        
        # Start server in background
        def run_server():
            subprocess.run([sys.executable, "-m", "uvicorn", "main:app", "--reload", "--port", "8000"])
        
        server_thread = threading.Thread(target=run_server, daemon=True)
        server_thread.start()
        
        print("⏳ Waiting 5 seconds for server to start...")
        time.sleep(5)
        
        # Now test
        test_api()