# Copyright 2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Fine-tuning utilities for the Medical Agent.
"""

import os
import logging
from typing import Dict, Any, List, Optional
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import (
    AutoProcessor, AutoModelForImageTextToText, BitsAndBytesConfig,
    SFTConfig
)
from peft import LoraConfig
from trl import SFTTrainer

from .utils import setup_logging, check_gpu_support, get_model_config


class MedicalAgentFineTuner:
    """
    Fine-tuning utilities for the Medical Agent.
    """
    
    def __init__(self, model_variant: str = "4b-it"):
        """
        Initialize the fine-tuner.
        
        Args:
            model_variant: Model variant to fine-tune
        """
        self.logger = setup_logging()
        self.model_variant = model_variant
        self.config = get_model_config()
        self.gpu_info = check_gpu_support()
        
        # Model components
        self.model = None
        self.processor = None
        self.trainer = None
        
        # Training configuration
        self.training_args = None
        self.peft_config = None
        
    def setup_model(self):
        """Set up the model for fine-tuning."""
        try:
            model_id = f"google/medgemma-{self.model_variant}"
            self.logger.info(f"Loading model for fine-tuning: {model_id}")
            
            # Check GPU support
            if self.gpu_info["available"] and not self.gpu_info.get("bfloat16_support", False):
                raise ValueError("GPU does not support bfloat16. Please use a GPU that supports bfloat16.")
            
            # Model configuration
            model_kwargs = {
                "attn_implementation": "eager",
                "torch_dtype": torch.bfloat16,
                "device_map": "auto",
            }
            
            # Add quantization for 4-bit loading
            if "4b" in self.model_variant:
                model_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=model_kwargs["torch_dtype"],
                    bnb_4bit_quant_storage=model_kwargs["torch_dtype"],
                )
            
            # Load model and processor
            self.model = AutoModelForImageTextToText.from_pretrained(
                model_id, 
                **model_kwargs,
                token=self.config.get("hf_token")
            )
            self.processor = AutoProcessor.from_pretrained(
                model_id,
                token=self.config.get("hf_token")
            )
            
            # Set padding side
            self.processor.tokenizer.padding_side = "right"
            
            self.logger.info("Model loaded successfully for fine-tuning")
            
        except Exception as e:
            self.logger.error(f"Failed to load model for fine-tuning: {str(e)}")
            raise
    
    def setup_lora_config(self, r: int = 16, lora_alpha: int = 16, lora_dropout: float = 0.05):
        """Set up LoRA configuration for parameter-efficient fine-tuning."""
        self.peft_config = LoraConfig(
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            r=r,
            bias="none",
            target_modules="all-linear",
            task_type="CAUSAL_LM",
            modules_to_save=[
                "lm_head",
                "embed_tokens",
            ],
        )
        self.logger.info("LoRA configuration set up successfully")
    
    def setup_training_config(self, 
                            output_dir: str = "medgemma-finetuned",
                            num_train_epochs: int = 1,
                            learning_rate: float = 2e-4,
                            per_device_train_batch_size: int = 4,
                            gradient_accumulation_steps: int = 4):
        """Set up training configuration."""
        self.training_args = SFTConfig(
            output_dir=output_dir,
            num_train_epochs=num_train_epochs,
            per_device_train_batch_size=per_device_train_batch_size,
            per_device_eval_batch_size=per_device_train_batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            gradient_checkpointing=True,
            optim="adamw_torch_fused",
            logging_steps=50,
            save_strategy="epoch",
            eval_strategy="steps",
            eval_steps=50,
            learning_rate=learning_rate,
            bf16=True,
            max_grad_norm=0.3,
            warmup_ratio=0.03,
            lr_scheduler_type="linear",
            push_to_hub=True,
            report_to="tensorboard",
            gradient_checkpointing_kwargs={"use_reentrant": False},
            dataset_kwargs={"skip_prepare_dataset": True},
            remove_unused_columns=False,
            label_names=["labels"],
        )
        self.logger.info("Training configuration set up successfully")
    
    def prepare_dataset(self, dataset_path: str, train_size: int = 9000, validation_size: int = 1000):
        """Prepare dataset for fine-tuning."""
        try:
            self.logger.info(f"Loading dataset from: {dataset_path}")
            
            # Load dataset
            data = load_dataset(dataset_path, split="train")
            
            # Split into train and validation
            data = data.train_test_split(
                train_size=train_size,
                test_size=validation_size,
                shuffle=True,
                seed=42,
            )
            # Rename test to validation
            data["validation"] = data.pop("test")
            
            self.logger.info(f"Dataset prepared: {data}")
            return data
            
        except Exception as e:
            self.logger.error(f"Failed to prepare dataset: {str(e)}")
            raise
    
    def format_data_for_training(self, data, tissue_classes: Optional[List[str]] = None):
        """Format data for training with multimodal inputs."""
        if tissue_classes is None:
            tissue_classes = [
                "A: adipose",
                "B: background", 
                "C: debris",
                "D: lymphocytes",
                "E: mucus",
                "F: smooth muscle",
                "G: normal colon mucosa",
                "H: cancer-associated stroma",
                "I: colorectal adenocarcinoma epithelium"
            ]
        
        options = "\n".join(tissue_classes)
        prompt = f"What is the most likely tissue type shown in the histopathology image?\n{options}"
        
        def format_data(example):
            example["messages"] = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": prompt},
                    ],
                },
                {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": tissue_classes[example["label"]]},
                    ],
                },
            ]
            return example
        
        formatted_data = data.map(format_data)
        self.logger.info("Data formatted for training")
        return formatted_data
    
    def setup_data_collator(self):
        """Set up custom data collator for image-text data."""
        def collate_fn(examples):
            texts = []
            images = []
            for example in examples:
                images.append([example["image"].convert("RGB")])
                texts.append(self.processor.apply_chat_template(
                    example["messages"], add_generation_prompt=False, tokenize=False
                ).strip())
            
            # Tokenize the texts and process the images
            batch = self.processor(
                text=texts, 
                images=images, 
                return_tensors="pt", 
                padding=True
            )
            
            # The labels are the input_ids, with the padding and image tokens masked
            labels = batch["input_ids"].clone()
            
            # Mask image tokens
            image_token_id = [
                self.processor.tokenizer.convert_tokens_to_ids(
                    self.processor.tokenizer.special_tokens_map["boi_token"]
                )
            ]
            # Mask tokens that are not used in the loss computation
            labels[labels == self.processor.tokenizer.pad_token_id] = -100
            labels[labels == image_token_id] = -100
            labels[labels == 262144] = -100
            
            batch["labels"] = labels
            return batch
        
        return collate_fn
    
    def setup_trainer(self, train_dataset, eval_dataset):
        """Set up the SFTTrainer."""
        if self.model is None or self.processor is None:
            raise ValueError("Model and processor must be set up before creating trainer")
        
        if self.training_args is None:
            raise ValueError("Training configuration must be set up before creating trainer")
        
        if self.peft_config is None:
            raise ValueError("LoRA configuration must be set up before creating trainer")
        
        data_collator = self.setup_data_collator()
        
        self.trainer = SFTTrainer(
            model=self.model,
            args=self.training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            peft_config=self.peft_config,
            processing_class=self.processor,
            data_collator=data_collator,
        )
        
        self.logger.info("Trainer set up successfully")
    
    def train(self):
        """Start the fine-tuning process."""
        if self.trainer is None:
            raise ValueError("Trainer must be set up before training")
        
        try:
            self.logger.info("Starting fine-tuning...")
            self.trainer.train()
            self.logger.info("Fine-tuning completed successfully")
        except Exception as e:
            self.logger.error(f"Fine-tuning failed: {str(e)}")
            raise
    
    def save_model(self, output_path: str):
        """Save the fine-tuned model."""
        if self.trainer is None:
            raise ValueError("Trainer must be set up before saving model")
        
        try:
            self.trainer.save_model(output_path)
            self.logger.info(f"Model saved to: {output_path}")
        except Exception as e:
            self.logger.error(f"Failed to save model: {str(e)}")
            raise
    
    def cleanup(self):
        """Clean up resources."""
        if self.model is not None:
            del self.model
        if self.trainer is not None:
            del self.trainer
        if hasattr(torch.cuda, 'empty_cache'):
            torch.cuda.empty_cache()
        self.logger.info("Fine-tuning resources cleaned up")


def run_finetuning(dataset_path: str, 
                   model_variant: str = "4b-it",
                   output_dir: str = "medgemma-finetuned",
                   num_epochs: int = 1,
                   learning_rate: float = 2e-4):
    """
    Run fine-tuning with default settings.
    
    Args:
        dataset_path: Path to the dataset
        model_variant: Model variant to fine-tune
        output_dir: Output directory for the fine-tuned model
        num_epochs: Number of training epochs
        learning_rate: Learning rate for training
    """
    # Initialize fine-tuner
    fine_tuner = MedicalAgentFineTuner(model_variant=model_variant)
    
    try:
        # Set up model
        fine_tuner.setup_model()
        
        # Set up configurations
        fine_tuner.setup_lora_config()
        fine_tuner.setup_training_config(
            output_dir=output_dir,
            num_train_epochs=num_epochs,
            learning_rate=learning_rate
        )
        
        # Prepare dataset
        data = fine_tuner.prepare_dataset(dataset_path)
        formatted_data = fine_tuner.format_data_for_training(data)
        
        # Set up trainer
        fine_tuner.setup_trainer(
            train_dataset=formatted_data["train"],
            eval_dataset=formatted_data["validation"]
        )
        
        # Train
        fine_tuner.train()
        
        # Save model
        fine_tuner.save_model(output_dir)
        
        print(f"Fine-tuning completed! Model saved to: {output_dir}")
        
    except Exception as e:
        print(f"Fine-tuning failed: {str(e)}")
        raise
    finally:
        fine_tuner.cleanup()


if __name__ == "__main__":
    # Example usage
    run_finetuning(
        dataset_path="./NCT-CRC-HE-100K",
        model_variant="4b-it",
        output_dir="./medgemma-finetuned-crc",
        num_epochs=1,
        learning_rate=2e-4
    ) 