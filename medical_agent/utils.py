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
Utility functions for the medical agent.
"""

import os
import uuid
import logging
import time
from typing import Optional, Dict, Any
from pathlib import Path
import requests
from PIL import Image
import torch
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


def setup_logging(level: str = "INFO") -> logging.Logger:
    """Set up logging configuration."""
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler('medical_agent.log')
        ]
    )
    return logging.getLogger(__name__)


def generate_report_id() -> str:
    """Generate a unique report ID."""
    return f"report_{uuid.uuid4().hex[:8]}"


def download_image(url: str, save_path: Optional[str] = None) -> str:
    """Download an image from URL and return the local path."""
    try:
        response = requests.get(url, stream=True)
        response.raise_for_status()
        
        if save_path is None:
            # Create temp directory if it doesn't exist
            temp_dir = Path("temp_images")
            temp_dir.mkdir(exist_ok=True)
            filename = f"image_{uuid.uuid4().hex[:8]}.jpg"
            save_path = temp_dir / filename
        
        with open(save_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        
        return str(save_path)
    except Exception as e:
        raise ValueError(f"Failed to download image from {url}: {str(e)}")


def validate_image(image_path: str) -> bool:
    """Validate that the image file exists and can be opened."""
    try:
        with Image.open(image_path) as img:
            img.verify()
        return True
    except Exception:
        return False


def get_image_info(image_path: str) -> Dict[str, Any]:
    """Get basic information about an image."""
    try:
        with Image.open(image_path) as img:
            return {
                "format": img.format,
                "mode": img.mode,
                "size": img.size,
                "width": img.width,
                "height": img.height
            }
    except Exception as e:
        raise ValueError(f"Failed to get image info: {str(e)}")


def check_gpu_support() -> Dict[str, Any]:
    """Check GPU support and capabilities."""
    gpu_info = {
        "available": torch.cuda.is_available(),
        "count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "current_device": torch.cuda.current_device() if torch.cuda.is_available() else None,
        "device_name": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        "memory_allocated": torch.cuda.memory_allocated() if torch.cuda.is_available() else 0,
        "memory_reserved": torch.cuda.memory_reserved() if torch.cuda.is_available() else 0,
    }
    
    if gpu_info["available"]:
        # Check bfloat16 support
        try:
            capability = torch.cuda.get_device_capability()
            gpu_info["bfloat16_support"] = capability[0] >= 8
        except Exception:
            gpu_info["bfloat16_support"] = False
    
    return gpu_info


def get_model_config() -> Dict[str, Any]:
    """Get model configuration from environment variables."""
    return {
        "model_variant": os.getenv("MODEL_VARIANT", "4b-it"),
        "hf_token": os.getenv("HF_TOKEN"),
        "google_project_id": os.getenv("GOOGLE_CLOUD_PROJECT"),
        "google_region": os.getenv("GOOGLE_CLOUD_REGION"),
        "use_vertex_ai": os.getenv("USE_VERTEX_AI", "false").lower() == "true",
        "endpoint_id": os.getenv("ENDPOINT_ID"),
        "endpoint_region": os.getenv("ENDPOINT_REGION"),
    }


def format_prompt_for_analysis(image_type: str, prompt: str, include_differential: bool = True, 
                              include_recommendations: bool = True) -> str:
    """Format a prompt for medical image analysis."""
    base_prompt = f"You are an expert medical AI assistant. Analyze this {image_type} image and provide a comprehensive medical report."
    
    if include_differential:
        base_prompt += " Include a differential diagnosis."
    
    if include_recommendations:
        base_prompt += " Provide clinical recommendations."
    
    base_prompt += f"\n\nUser request: {prompt}"
    
    return base_prompt


def extract_findings_from_response(response: str) -> Dict[str, Any]:
    """Extract structured findings from model response."""
    # This is a simple extraction - in practice, you might want to use
    # more sophisticated parsing or structured output from the model
    findings = {
        "summary": "",
        "findings": [],
        "differential_diagnosis": [],
        "recommendations": [],
        "confidence_score": 0.8  # Default confidence
    }
    
    # Simple keyword-based extraction
    lines = response.split('\n')
    current_section = None
    
    for line in lines:
        line = line.strip()
        if not line:
            continue
            
        if any(keyword in line.lower() for keyword in ['summary', 'overview']):
            current_section = 'summary'
        elif any(keyword in line.lower() for keyword in ['finding', 'abnormality', 'lesion']):
            current_section = 'findings'
        elif any(keyword in line.lower() for keyword in ['differential', 'diagnosis']):
            current_section = 'differential'
        elif any(keyword in line.lower() for keyword in ['recommendation', 'suggestion']):
            current_section = 'recommendations'
        else:
            if current_section == 'summary':
                findings['summary'] += line + ' '
            elif current_section == 'findings':
                findings['findings'].append(line)
            elif current_section == 'differential':
                findings['differential_diagnosis'].append(line)
            elif current_section == 'recommendations':
                findings['recommendations'].append(line)
    
    return findings


class Timer:
    """Context manager for timing operations."""
    
    def __init__(self, name: str = "Operation"):
        self.name = name
        self.start_time = None
        self.end_time = None
    
    def __enter__(self):
        self.start_time = time.time()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.end_time = time.time()
        elapsed = self.end_time - self.start_time
        print(f"{self.name} completed in {elapsed:.2f} seconds")
    
    @property
    def elapsed(self) -> float:
        """Get elapsed time in seconds."""
        if self.start_time is None:
            return 0.0
        end_time = self.end_time or time.time()
        return end_time - self.start_time 