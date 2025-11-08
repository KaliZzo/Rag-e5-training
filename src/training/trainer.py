"""
Training logic for embedding models.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

import torch
from sentence_transformers import SentenceTransformer, InputExample, LoggingHandler
from sentence_transformers import evaluation
from torch.utils.data import DataLoader

from src.models.losses import get_loss_function
from src.utils.io import load_jsonl

logging.basicConfig(
    format='%(asctime)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
    level=logging.INFO,
    handlers=[LoggingHandler()]
)
logger = logging.getLogger(__name__)


class EmbeddingTrainer:
    """Trainer for embedding models."""
    
    def __init__(
        self,
        model_name: str,
        output_dir: str,
        max_seq_length: int = 512,
        query_prefix: str = "query: ",
        passage_prefix: str = "passage: ",
    ):
        """
        Initialize trainer.
        
        Args:
            model_name: HuggingFace model name
            output_dir: Output directory for checkpoints
            max_seq_length: Maximum sequence length
            query_prefix: Prefix for queries
            passage_prefix: Prefix for passages
        """
        self.model_name = model_name
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.max_seq_length = max_seq_length
        self.query_prefix = query_prefix
        self.passage_prefix = passage_prefix
        
        # Load model
        logger.info(f"Loading model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.model.max_seq_length = max_seq_length
        
        logger.info(f"Model loaded. Embedding dim: {self.model.get_sentence_embedding_dimension()}")
    
    def load_pairs(self, pairs_path: Path) -> List[InputExample]:
        """
        Load query-passage pairs from JSONL.
        
        Args:
            pairs_path: Path to pairs.jsonl
        
        Returns:
            List of InputExample objects
        """
        logger.info(f"Loading pairs from {pairs_path}")
        pairs_data = load_jsonl(pairs_path)
        
        examples = []
        for pair in pairs_data:
            query = self.query_prefix + pair["query"]
            positive = self.passage_prefix + pair["positive"]
            
            example = InputExample(texts=[query, positive])
            examples.append(example)
        
        logger.info(f"Loaded {len(examples)} training examples")
        return examples
    
    def load_pairs_with_hard_negatives(
        self,
        pairs_path: Path,
        max_hard_negatives: int = 2,
    ) -> List[InputExample]:
        """
        Load pairs with hard negatives.
        
        Args:
            pairs_path: Path to pairs with hard_negatives
            max_hard_negatives: Max number of hard negatives to use
        
        Returns:
            List of InputExample objects with hard negatives
        """
        logger.info(f"Loading pairs with hard negatives from {pairs_path}")
        pairs_data = load_jsonl(pairs_path)
        
        examples = []
        for pair in pairs_data:
            query = self.query_prefix + pair["query"]
            positive = self.passage_prefix + pair["positive"]
            
            # Add hard negatives if available
            texts = [query, positive]
            if "hard_negatives" in pair and pair["hard_negatives"]:
                hard_negs = pair["hard_negatives"][:max_hard_negatives]
                for neg in hard_negs:
                    texts.append(self.passage_prefix + neg)
            
            example = InputExample(texts=texts)
            examples.append(example)
        
        logger.info(f"Loaded {len(examples)} examples with hard negatives")
        return examples
    
    def train(
        self,
        train_pairs_path: Path,
        val_pairs_path: Optional[Path] = None,
        epochs: int = 1,
        batch_size: int = 32,
        learning_rate: float = 2e-5,
        warmup_steps: int = 500,
        eval_steps: int = 500,
        save_steps: int = 1000,
        loss_name: str = "MultipleNegativesRankingLoss",
        use_hard_negatives: bool = False,
        fp16: bool = False,
        **kwargs,
    ):
        """
        Train the model.
        
        Args:
            train_pairs_path: Path to training pairs
            val_pairs_path: Path to validation pairs (optional)
            epochs: Number of epochs
            batch_size: Batch size
            learning_rate: Learning rate
            warmup_steps: Warmup steps
            eval_steps: Evaluation frequency
            save_steps: Save frequency
            loss_name: Loss function name
            use_hard_negatives: Use hard negatives
            fp16: Use mixed precision
            **kwargs: Additional arguments
        """
        logger.info("="*60)
        logger.info("Starting Training")
        logger.info("="*60)
        logger.info(f"Model: {self.model_name}")
        logger.info(f"Output dir: {self.output_dir}")
        logger.info(f"Epochs: {epochs}")
        logger.info(f"Batch size: {batch_size}")
        logger.info(f"Learning rate: {learning_rate}")
        logger.info(f"Loss: {loss_name}")
        logger.info(f"Use hard negatives: {use_hard_negatives}")
        logger.info(f"FP16: {fp16}")
        logger.info("="*60)
        
        # Load training data
        if use_hard_negatives:
            train_examples = self.load_pairs_with_hard_negatives(train_pairs_path)
        else:
            train_examples = self.load_pairs(train_pairs_path)
        
        # Create DataLoader
        train_dataloader = DataLoader(
            train_examples,
            shuffle=True,
            batch_size=batch_size,
        )
        
        # Get loss function
        train_loss = get_loss_function(loss_name, self.model)
        
        # Setup evaluator (optional)
        evaluator = None
        if val_pairs_path and val_pairs_path.exists():
            logger.info(f"Loading validation data from {val_pairs_path}")
            val_examples = self.load_pairs(val_pairs_path)
            
            # Create evaluator
            queries = {str(i): ex.texts[0] for i, ex in enumerate(val_examples[:1000])}  # Limit for speed
            corpus = {str(i): ex.texts[1] for i, ex in enumerate(val_examples[:1000])}
            relevant_docs = {str(i): {str(i)} for i in range(len(queries))}
            
            evaluator = evaluation.InformationRetrievalEvaluator(
                queries=queries,
                corpus=corpus,
                relevant_docs=relevant_docs,
                name="val",
            )
        
        # Train
        self.model.fit(
            train_objectives=[(train_dataloader, train_loss)],
            evaluator=evaluator,
            epochs=epochs,
            evaluation_steps=eval_steps if evaluator else 0,
            warmup_steps=warmup_steps,
            output_path=str(self.output_dir),
            save_best_model=True,
            optimizer_params={'lr': learning_rate},
            use_amp=fp16,
            checkpoint_path=str(self.output_dir),
            checkpoint_save_steps=save_steps,
            checkpoint_save_total_limit=3,
        )
        
        logger.info("="*60)
        logger.info("Training completed!")
        logger.info(f"Model saved to: {self.output_dir}")
        logger.info("="*60)
        
        # Save config
        config = {
            "model_name": self.model_name,
            "max_seq_length": self.max_seq_length,
            "query_prefix": self.query_prefix,
            "passage_prefix": self.passage_prefix,
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "loss_name": loss_name,
        }
        
        config_path = self.output_dir / "training_config.json"
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)
        
        logger.info(f"Config saved to: {config_path}")

