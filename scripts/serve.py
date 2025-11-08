#!/usr/bin/env python3
"""
Start the embedding API server.

Usage:
    python scripts/serve.py
    
    # With custom model/index
    MODEL_PATH=models/production/v1.0.0/model \
    INDEX_PATH=models/production/v1.0.0/index \
    python scripts/serve.py
    
    # Or use uvicorn directly
    uvicorn src.serving.api:app --host 0.0.0.0 --port 8000
"""

import argparse
import os


def main():
    parser = argparse.ArgumentParser(description="Start embedding API server")
    parser.add_argument(
        "--host",
        type=str,
        default="0.0.0.0",
        help="Host to bind to",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port to bind to",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="Path to model (optional, uses MODEL_PATH env var)",
    )
    parser.add_argument(
        "--index-path",
        type=str,
        default=None,
        help="Path to index (optional, uses INDEX_PATH env var)",
    )
    parser.add_argument(
        "--reload",
        action="store_true",
        help="Enable auto-reload (development)",
    )
    
    args = parser.parse_args()
    
    # Set environment variables if provided
    if args.model_path:
        os.environ["MODEL_PATH"] = args.model_path
    if args.index_path:
        os.environ["INDEX_PATH"] = args.index_path
    
    # Import and run
    import uvicorn
    
    print("="*60)
    print("🚀 Starting Embedding API Server")
    print("="*60)
    print(f"Host: {args.host}")
    print(f"Port: {args.port}")
    print(f"Model: {os.getenv('MODEL_PATH', 'models/production/latest/model')}")
    print(f"Index: {os.getenv('INDEX_PATH', 'models/production/latest/index')}")
    print("="*60)
    print(f"\nAPI docs: http://{args.host if args.host != '0.0.0.0' else 'localhost'}:{args.port}/docs")
    print("")
    
    uvicorn.run(
        "src.serving.api:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )


if __name__ == "__main__":
    main()

