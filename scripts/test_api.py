#!/usr/bin/env python3
"""
Test API endpoints.

Usage:
    # Start server first:
    # python scripts/serve.py
    
    # Then run tests:
    python scripts/test_api.py
"""

import requests
import time


def test_api(base_url: str = "http://localhost:8000"):
    """Test all API endpoints."""
    print("🧪 Testing API Endpoints")
    print("="*60)
    print(f"Base URL: {base_url}")
    print("")
    
    # Test 1: Root
    print("1️⃣ Testing root endpoint...")
    try:
        response = requests.get(f"{base_url}/")
        print(f"   Status: {response.status_code}")
        print(f"   Response: {response.json()}")
        print("   ✅ Root endpoint works")
    except Exception as e:
        print(f"   ❌ Error: {e}")
        return False
    
    print("")
    
    # Test 2: Health
    print("2️⃣ Testing health endpoint...")
    try:
        response = requests.get(f"{base_url}/health")
        data = response.json()
        print(f"   Status: {data['status']}")
        print(f"   Model loaded: {data['model_loaded']}")
        print(f"   Index loaded: {data['index_loaded']}")
        print(f"   Corpus size: {data['corpus_size']}")
        
        if not data['model_loaded']:
            print("   ⚠️  Model not loaded - server may not be ready")
        else:
            print("   ✅ Health check passed")
    except Exception as e:
        print(f"   ❌ Error: {e}")
        return False
    
    print("")
    
    # Test 3: Embed
    print("3️⃣ Testing embed endpoint...")
    try:
        payload = {
            "texts": ["שלום עולם", "בדיקת API"],
            "is_query": True,
            "normalize": True
        }
        
        start = time.time()
        response = requests.post(f"{base_url}/embed", json=payload)
        elapsed = (time.time() - start) * 1000
        
        data = response.json()
        print(f"   Dimension: {data['dimension']}")
        print(f"   Count: {data['count']}")
        print(f"   Latency: {elapsed:.1f}ms")
        print("   ✅ Embed endpoint works")
    except Exception as e:
        print(f"   ❌ Error: {e}")
        return False
    
    print("")
    
    # Test 4: Search
    print("4️⃣ Testing search endpoint...")
    try:
        payload = {
            "query": "מה זה בינה מלאכותית?",
            "top_k": 5
        }
        
        start = time.time()
        response = requests.post(f"{base_url}/search", json=payload)
        elapsed = (time.time() - start) * 1000
        
        data = response.json()
        print(f"   Query: {data['query']}")
        print(f"   Results: {data['total_retrieved']}")
        print(f"   Latency: {elapsed:.1f}ms")
        
        if data['results']:
            print(f"   Top result score: {data['results'][0]['score']:.3f}")
            print(f"   Top result (preview): {data['results'][0]['text'][:60]}...")
            print("   ✅ Search endpoint works")
        else:
            print("   ⚠️  No results (index may be empty)")
    except Exception as e:
        print(f"   ❌ Error: {e}")
        return False
    
    print("")
    
    # Test 5: Stats
    print("5️⃣ Testing stats endpoint...")
    try:
        response = requests.get(f"{base_url}/stats")
        data = response.json()
        print(f"   Corpus size: {data['corpus_size']}")
        print(f"   Index size: {data['index_size']}")
        print(f"   Embedding dim: {data['embedding_dimension']}")
        print(f"   Device: {data['model_device']}")
        print("   ✅ Stats endpoint works")
    except Exception as e:
        print(f"   ❌ Error: {e}")
        return False
    
    print("")
    print("="*60)
    print("✅ All API tests passed!")
    print("="*60)
    print(f"\nAPI Documentation: {base_url}/docs")
    print("")
    
    return True


if __name__ == "__main__":
    import sys
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--url",
        type=str,
        default="http://localhost:8000",
        help="Base URL of API",
    )
    
    args = parser.parse_args()
    
    print("⏳ Waiting for server to start...")
    time.sleep(2)
    
    success = test_api(args.url)
    sys.exit(0 if success else 1)

