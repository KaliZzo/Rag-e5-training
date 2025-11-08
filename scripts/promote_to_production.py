#!/usr/bin/env python3
"""
Promote a trained model to production.

Copies model from checkpoints to production directory with versioning.

Usage:
    python scripts/promote_to_production.py \
        --model-path models/checkpoints/e5_he_baseline \
        --version v1.0.0 \
        --description "Baseline E5-base fine-tuned on Hebrew"
"""

import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path


def promote_model(
    model_path: Path,
    version: str,
    description: str = "",
    production_dir: Path = Path("models/production"),
):
    """
    Promote model to production.
    
    Args:
        model_path: Path to trained model checkpoint
        version: Version string (e.g., v1.0.0)
        description: Description of the model
        production_dir: Production directory
    """
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    
    # Create production directory
    version_dir = production_dir / version
    if version_dir.exists():
        print(f"⚠️  Version {version} already exists. Overwriting...")
        shutil.rmtree(version_dir)
    
    version_dir.mkdir(parents=True, exist_ok=True)
    
    # Copy model files
    print(f"📦 Copying model from {model_path} to {version_dir}...")
    
    # Copy the entire model directory
    model_dest = version_dir / "model"
    shutil.copytree(model_path, model_dest)
    
    print(f"✅ Model copied to {model_dest}")
    
    # Create metadata
    metadata = {
        "version": version,
        "description": description,
        "source_path": str(model_path),
        "created_at": datetime.now().isoformat(),
    }
    
    # Try to load training config if exists
    training_config_path = model_path / "training_config.json"
    if training_config_path.exists():
        with open(training_config_path, 'r') as f:
            metadata["training_config"] = json.load(f)
    
    # Save metadata
    metadata_path = version_dir / "metadata.json"
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"✅ Metadata saved to {metadata_path}")
    
    # Update registry
    registry_path = production_dir / "registry.json"
    if registry_path.exists():
        with open(registry_path, 'r') as f:
            registry = json.load(f)
    else:
        registry = {"models": []}
    
    # Add or update entry
    model_entry = {
        "version": version,
        "description": description,
        "path": str(version_dir),
        "created_at": metadata["created_at"],
    }
    
    # Remove old entry if exists
    registry["models"] = [m for m in registry["models"] if m["version"] != version]
    registry["models"].append(model_entry)
    
    # Sort by version (newest first)
    registry["models"].sort(key=lambda x: x["created_at"], reverse=True)
    
    # Save registry
    with open(registry_path, 'w') as f:
        json.dump(registry, f, indent=2)
    
    print(f"✅ Registry updated: {registry_path}")
    
    # Create 'latest' symlink
    latest_link = production_dir / "latest"
    if latest_link.exists():
        latest_link.unlink()
    
    latest_link.symlink_to(version, target_is_directory=True)
    print(f"✅ Created 'latest' symlink -> {version}")
    
    print("\n" + "="*60)
    print(f"✅ Model promoted to production!")
    print("="*60)
    print(f"Version: {version}")
    print(f"Path: {version_dir}")
    print(f"Registry: {registry_path}")
    print(f"\nTo use in serving:")
    print(f"  python scripts/serve.py --model-path {model_dest}")


def main():
    parser = argparse.ArgumentParser(description="Promote model to production")
    parser.add_argument(
        "--model-path",
        type=Path,
        required=True,
        help="Path to trained model checkpoint",
    )
    parser.add_argument(
        "--version",
        type=str,
        required=True,
        help="Version string (e.g., v1.0.0)",
    )
    parser.add_argument(
        "--description",
        type=str,
        default="",
        help="Description of the model",
    )
    parser.add_argument(
        "--production-dir",
        type=Path,
        default=Path("models/production"),
        help="Production directory (default: models/production)",
    )
    
    args = parser.parse_args()
    
    promote_model(
        model_path=args.model_path,
        version=args.version,
        description=args.description,
        production_dir=args.production_dir,
    )


if __name__ == "__main__":
    main()

