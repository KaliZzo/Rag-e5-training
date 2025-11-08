#!/usr/bin/env python3
"""
Training script for embedding models.

Usage:
    # Train with default config
    python scripts/train.py

    # Train with specific experiment
    python scripts/train.py experiment=baseline

    # Override parameters
    python scripts/train.py experiment=baseline training.epochs=3 training.batch_size=64

    # With Hydra multirun (multiple experiments)
    python scripts/train.py -m experiment=baseline,exp001
"""

import logging
from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf

from src.training.trainer import EmbeddingTrainer
from src.utils.logging import setup_logging

logger = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig):
    """Main training function."""
    # Setup logging
    setup_logging(cfg.logging.level)
    
    logger.info("="*80)
    logger.info("Embedding Model Training")
    logger.info("="*80)
    logger.info("\nConfiguration:")
    logger.info(OmegaConf.to_yaml(cfg))
    logger.info("="*80)
    
    # Get configuration
    model_name = cfg.model.name
    max_seq_length = cfg.model.get("max_seq_length", 512)
    query_prefix = cfg.model.get("query_prefix", "query: ")
    passage_prefix = cfg.model.get("passage_prefix", "passage: ")
    
    # Training config
    train_pairs_path = Path(cfg.data.train_pairs)
    val_pairs_path = Path(cfg.data.get("val_pairs", "data/processed/val/pairs.jsonl"))
    
    epochs = cfg.training.get("epochs", 1)
    batch_size = cfg.training.get("batch_size", 32)
    learning_rate = cfg.training.get("learning_rate", 2e-5)
    warmup_steps = cfg.training.get("warmup_steps", 500)
    eval_steps = cfg.training.get("eval_steps", 500)
    save_steps = cfg.training.get("save_steps", 1000)
    output_dir = cfg.training.get("output_dir", "models/checkpoints/default")
    
    loss_name = cfg.training.get("loss", "MultipleNegativesRankingLoss")
    fp16 = cfg.training.get("fp16", False)
    
    use_hard_negatives = cfg.training.get("use_hard_negatives", False)
    
    # Validate data paths
    if not train_pairs_path.exists():
        raise FileNotFoundError(f"Training data not found: {train_pairs_path}")
    
    logger.info(f"\n📊 Data:")
    logger.info(f"  Train: {train_pairs_path}")
    logger.info(f"  Val: {val_pairs_path if val_pairs_path.exists() else 'Not provided'}")
    
    logger.info(f"\n🤖 Model:")
    logger.info(f"  Name: {model_name}")
    logger.info(f"  Max length: {max_seq_length}")
    
    logger.info(f"\n⚙️  Training:")
    logger.info(f"  Epochs: {epochs}")
    logger.info(f"  Batch size: {batch_size}")
    logger.info(f"  Learning rate: {learning_rate}")
    logger.info(f"  Loss: {loss_name}")
    logger.info(f"  FP16: {fp16}")
    logger.info(f"  Output: {output_dir}")
    logger.info("")
    
    # Initialize trainer
    trainer = EmbeddingTrainer(
        model_name=model_name,
        output_dir=output_dir,
        max_seq_length=max_seq_length,
        query_prefix=query_prefix,
        passage_prefix=passage_prefix,
    )
    
    # Train
    trainer.train(
        train_pairs_path=train_pairs_path,
        val_pairs_path=val_pairs_path if val_pairs_path.exists() else None,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        warmup_steps=warmup_steps,
        eval_steps=eval_steps,
        save_steps=save_steps,
        loss_name=loss_name,
        use_hard_negatives=use_hard_negatives,
        fp16=fp16,
    )
    
    logger.info("\n" + "="*80)
    logger.info("✅ Training completed successfully!")
    logger.info("="*80)
    logger.info(f"\n📁 Model saved to: {output_dir}")
    logger.info(f"\nTo evaluate:")
    logger.info(f"  python scripts/evaluate.py model_path={output_dir}")
    logger.info(f"\nTo serve:")
    logger.info(f"  python scripts/serve.py model_path={output_dir}")
    logger.info("")


if __name__ == "__main__":
    main()

