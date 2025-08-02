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
Data models for medical reports and analysis results.
"""

from datetime import datetime
from enum import Enum
from typing import Dict, List, Optional, Any
from pydantic import BaseModel, Field


class ImageType(str, Enum):
    """Supported medical image types."""
    XRAY = "xray"
    CT_SCAN = "ct_scan"
    MRI = "mri"
    HISTOPATHOLOGY = "histopathology"
    ULTRASOUND = "ultrasound"
    ENDOSCOPY = "endoscopy"
    OTHER = "other"


class SeverityLevel(str, Enum):
    """Severity levels for medical findings."""
    NORMAL = "normal"
    MILD = "mild"
    MODERATE = "moderate"
    SEVERE = "severe"
    CRITICAL = "critical"


class Finding(BaseModel):
    """A medical finding identified in the analysis."""
    description: str = Field(..., description="Description of the finding")
    location: Optional[str] = Field(None, description="Anatomical location")
    severity: SeverityLevel = Field(SeverityLevel.MILD, description="Severity level")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score")
    recommendations: List[str] = Field(default_factory=list, description="Clinical recommendations")


class MedicalReport(BaseModel):
    """A comprehensive medical report generated from image analysis."""
    report_id: str = Field(..., description="Unique report identifier")
    timestamp: datetime = Field(default_factory=datetime.now, description="Report generation timestamp")
    image_type: ImageType = Field(..., description="Type of medical image analyzed")
    
    # Analysis results
    summary: str = Field(..., description="Executive summary of findings")
    findings: List[Finding] = Field(default_factory=list, description="Detailed findings")
    normal_structures: List[str] = Field(default_factory=list, description="Normal anatomical structures identified")
    
    # Clinical information
    clinical_impression: str = Field(..., description="Clinical impression and interpretation")
    differential_diagnosis: List[str] = Field(default_factory=list, description="Differential diagnosis")
    recommendations: List[str] = Field(default_factory=list, description="Clinical recommendations")
    
    # Technical details
    image_quality: str = Field(..., description="Assessment of image quality")
    limitations: List[str] = Field(default_factory=list, description="Analysis limitations")
    
    # Metadata
    model_used: str = Field(..., description="AI model used for analysis")
    processing_time: float = Field(..., description="Processing time in seconds")
    confidence_score: float = Field(..., ge=0.0, le=1.0, description="Overall confidence score")


class AnalysisResult(BaseModel):
    """Result of a medical image analysis."""
    success: bool = Field(..., description="Whether the analysis was successful")
    report: Optional[MedicalReport] = Field(None, description="Generated medical report")
    error_message: Optional[str] = Field(None, description="Error message if analysis failed")
    processing_time: float = Field(..., description="Total processing time in seconds")
    model_info: Dict[str, Any] = Field(default_factory=dict, description="Model information")


class ChatMessage(BaseModel):
    """A message in a medical chat conversation."""
    role: str = Field(..., description="Role of the message sender (user/assistant)")
    content: str = Field(..., description="Message content")
    timestamp: datetime = Field(default_factory=datetime.now, description="Message timestamp")
    image_url: Optional[str] = Field(None, description="Optional image URL for multimodal messages")


class ChatRequest(BaseModel):
    """Request for medical chat interaction."""
    messages: List[ChatMessage] = Field(..., description="Conversation history")
    system_prompt: Optional[str] = Field(None, description="System prompt for the AI")
    max_tokens: int = Field(default=500, description="Maximum tokens for response")
    temperature: float = Field(default=0.0, ge=0.0, le=2.0, description="Response creativity")


class AnalysisRequest(BaseModel):
    """Request for medical image analysis."""
    image_path: Optional[str] = Field(None, description="Path to image file")
    image_url: Optional[str] = Field(None, description="URL to image")
    image_type: ImageType = Field(..., description="Type of medical image")
    prompt: str = Field(..., description="Analysis prompt")
    include_differential: bool = Field(default=True, description="Include differential diagnosis")
    include_recommendations: bool = Field(default=True, description="Include clinical recommendations") 