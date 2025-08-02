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
Main Medical Agent class for image analysis and report generation.
"""

import os
import logging
from typing import Optional, Dict, Any, List
from pathlib import Path

import torch
from transformers import AutoProcessor, AutoModelForImageTextToText, BitsAndBytesConfig
import google.auth
import openai
from google.cloud import aiplatform

from .models import (
    MedicalReport, AnalysisResult, ImageType, Finding, SeverityLevel,
    ChatMessage, ChatRequest, AnalysisRequest
)
from .utils import (
    setup_logging, generate_report_id, download_image, validate_image,
    get_image_info, check_gpu_support, get_model_config, format_prompt_for_analysis,
    extract_findings_from_response, Timer
)


class MedicalAgent:
    """
    A comprehensive medical AI agent for image analysis and report generation.
    """
    
    def __init__(self, model_variant: str = "4b-it", use_vertex_ai: bool = False):
        """
        Initialize the Medical Agent.
        
        Args:
            model_variant: Model variant to use ("4b-it" or "27b-text-it")
            use_vertex_ai: Whether to use Vertex AI deployment
        """
        self.logger = setup_logging()
        self.model_variant = model_variant
        self.use_vertex_ai = use_vertex_ai
        
        # Initialize model and processor
        self.model = None
        self.processor = None
        self.endpoint = None
        
        # Load configuration
        self.config = get_model_config()
        self.gpu_info = check_gpu_support()
        
        # Initialize the model
        self._initialize_model()
    
    def _initialize_model(self):
        """Initialize the model based on configuration."""
        if self.use_vertex_ai:
            self._initialize_vertex_ai()
        else:
            self._initialize_local_model()
    
    def _initialize_local_model(self):
        """Initialize local model using Hugging Face."""
        try:
            model_id = f"google/medgemma-{self.model_variant}"
            self.logger.info(f"Loading model: {model_id}")
            
            # Check GPU support for bfloat16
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
            
            self.logger.info("Model loaded successfully")
            
        except Exception as e:
            self.logger.error(f"Failed to load local model: {str(e)}")
            raise
    
    def _initialize_vertex_ai(self):
        """Initialize Vertex AI endpoint."""
        try:
            # Initialize Vertex AI
            aiplatform.init(
                project=self.config["google_project_id"],
                location=self.config["google_region"]
            )
            
            # Get endpoint
            self.endpoint = aiplatform.Endpoint(
                endpoint_name=self.config["endpoint_id"],
                project=self.config["google_project_id"],
                location=self.config["endpoint_region"],
            )
            
            self.logger.info("Vertex AI endpoint initialized successfully")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize Vertex AI: {str(e)}")
            raise
    
    def generate_report(self, 
                       image_path: Optional[str] = None,
                       image_url: Optional[str] = None,
                       image_type: ImageType = ImageType.XRAY,
                       prompt: str = "Analyze this medical image and provide a comprehensive report",
                       include_differential: bool = True,
                       include_recommendations: bool = True) -> AnalysisResult:
        """
        Generate a medical report from an image.
        
        Args:
            image_path: Path to local image file
            image_url: URL to image
            image_type: Type of medical image
            prompt: Analysis prompt
            include_differential: Include differential diagnosis
            include_recommendations: Include clinical recommendations
            
        Returns:
            AnalysisResult with the generated report
        """
        with Timer("Image Analysis"):
            try:
                # Validate inputs
                if not image_path and not image_url:
                    raise ValueError("Either image_path or image_url must be provided")
                
                # Download image if URL provided
                if image_url:
                    image_path = download_image(image_url)
                
                # Validate image
                if not validate_image(image_path):
                    raise ValueError(f"Invalid image file: {image_path}")
                
                # Get image info
                image_info = get_image_info(image_path)
                self.logger.info(f"Processing image: {image_info}")
                
                # Format prompt
                formatted_prompt = format_prompt_for_analysis(
                    image_type.value, prompt, include_differential, include_recommendations
                )
                
                # Generate response
                if self.use_vertex_ai:
                    response = self._generate_vertex_ai_response(image_path, formatted_prompt)
                else:
                    response = self._generate_local_response(image_path, formatted_prompt)
                
                # Extract findings
                findings = extract_findings_from_response(response)
                
                # Create medical report
                report = self._create_medical_report(
                    image_type, findings, image_info, response
                )
                
                return AnalysisResult(
                    success=True,
                    report=report,
                    processing_time=Timer.elapsed,
                    model_info={
                        "model_variant": self.model_variant,
                        "use_vertex_ai": self.use_vertex_ai,
                        "gpu_info": self.gpu_info
                    }
                )
                
            except Exception as e:
                self.logger.error(f"Analysis failed: {str(e)}")
                return AnalysisResult(
                    success=False,
                    error_message=str(e),
                    processing_time=Timer.elapsed,
                    model_info={
                        "model_variant": self.model_variant,
                        "use_vertex_ai": self.use_vertex_ai
                    }
                )
    
    def _generate_local_response(self, image_path: str, prompt: str) -> str:
        """Generate response using local model."""
        try:
            # Load and process image
            from PIL import Image
            image = Image.open(image_path).convert("RGB")
            
            # Process inputs
            inputs = self.processor(
                text=prompt,
                images=[image],
                return_tensors="pt"
            )
            
            # Generate response
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=500,
                    temperature=0.0,
                    do_sample=False
                )
            
            # Decode response
            response = self.processor.decode(outputs[0], skip_special_tokens=True)
            
            return response
            
        except Exception as e:
            self.logger.error(f"Local generation failed: {str(e)}")
            raise
    
    def _generate_vertex_ai_response(self, image_path: str, prompt: str) -> str:
        """Generate response using Vertex AI endpoint."""
        try:
            # Prepare instances for Vertex AI
            instances = [{
                "prompt": prompt,
                "multi_modal_data": {"image": image_path},
                "max_tokens": 500,
                "temperature": 0,
                "raw_response": True,
            }]
            
            # Get prediction
            response = self.endpoint.predict(instances=instances)
            prediction = response.predictions[0]
            
            return prediction
            
        except Exception as e:
            self.logger.error(f"Vertex AI generation failed: {str(e)}")
            raise
    
    def _create_medical_report(self, image_type: ImageType, findings: Dict[str, Any], 
                              image_info: Dict[str, Any], raw_response: str) -> MedicalReport:
        """Create a structured medical report from findings."""
        
        # Create findings objects
        findings_list = []
        for finding_desc in findings.get("findings", []):
            finding = Finding(
                description=finding_desc,
                confidence=0.8,  # Default confidence
                severity=SeverityLevel.MILD
            )
            findings_list.append(finding)
        
        # Create report
        report = MedicalReport(
            report_id=generate_report_id(),
            image_type=image_type,
            summary=findings.get("summary", "Analysis completed"),
            findings=findings_list,
            clinical_impression=raw_response,
            differential_diagnosis=findings.get("differential_diagnosis", []),
            recommendations=findings.get("recommendations", []),
            image_quality=f"Format: {image_info.get('format', 'Unknown')}, "
                         f"Size: {image_info.get('width', 0)}x{image_info.get('height', 0)}",
            limitations=[
                "AI-generated analysis - should be reviewed by qualified medical professionals",
                "Limited to visible features in the provided image",
                "May not detect subtle or complex pathologies"
            ],
            model_used=f"MedGemma-{self.model_variant}",
            processing_time=Timer.elapsed,
            confidence_score=findings.get("confidence_score", 0.8)
        )
        
        return report
    
    def chat(self, request: ChatRequest) -> str:
        """
        Generate a chat response for medical conversation.
        
        Args:
            request: Chat request with conversation history
            
        Returns:
            Generated response
        """
        try:
            # Format messages for the model
            messages = []
            for msg in request.messages:
                if msg.image_url:
                    # Handle multimodal message
                    content = [
                        {"type": "text", "text": msg.content},
                        {"type": "image_url", "image_url": {"url": msg.image_url}}
                    ]
                else:
                    content = msg.content
                
                messages.append({
                    "role": msg.role,
                    "content": content
                })
            
            # Generate response
            if self.use_vertex_ai:
                response = self._generate_vertex_ai_chat(messages, request)
            else:
                response = self._generate_local_chat(messages, request)
            
            return response
            
        except Exception as e:
            self.logger.error(f"Chat generation failed: {str(e)}")
            return f"Error generating response: {str(e)}"
    
    def _generate_local_chat(self, messages: List[Dict], request: ChatRequest) -> str:
        """Generate chat response using local model."""
        # For local model, we'll use a simplified approach
        # In practice, you'd want to use the model's chat template
        last_message = messages[-1]["content"]
        if isinstance(last_message, list):
            # Handle multimodal message
            text_content = next((item["text"] for item in last_message if item["type"] == "text"), "")
            return f"Response to: {text_content}"
        else:
            return f"Response to: {last_message}"
    
    def _generate_vertex_ai_chat(self, messages: List[Dict], request: ChatRequest) -> str:
        """Generate chat response using Vertex AI."""
        try:
            # Use OpenAI SDK with Vertex AI
            creds, project = google.auth.default()
            auth_req = google.auth.transport.requests.Request()
            creds.refresh(auth_req)
            
            # Configure client
            client = openai.OpenAI(
                base_url=f"https://{self.config['endpoint_region']}-aiplatform.googleapis.com/v1beta1/{self.endpoint.resource_name}",
                api_key=creds.token
            )
            
            # Generate response
            response = client.chat.completions.create(
                model="",
                messages=messages,
                max_tokens=request.max_tokens,
                temperature=request.temperature,
            )
            
            return response.choices[0].message.content
            
        except Exception as e:
            self.logger.error(f"Vertex AI chat failed: {str(e)}")
            raise
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the loaded model."""
        return {
            "model_variant": self.model_variant,
            "use_vertex_ai": self.use_vertex_ai,
            "gpu_info": self.gpu_info,
            "config": self.config
        }
    
    def cleanup(self):
        """Clean up resources."""
        if self.model is not None:
            del self.model
        if hasattr(torch.cuda, 'empty_cache'):
            torch.cuda.empty_cache()
        self.logger.info("Resources cleaned up") 