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
Tests for the Medical Agent.
"""

import pytest
import tempfile
import os
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock

from medical_agent import MedicalAgent
from medical_agent.models import (
    ImageType, SeverityLevel, Finding, MedicalReport, 
    AnalysisResult, ChatRequest, ChatMessage
)
from medical_agent.utils import (
    setup_logging, generate_report_id, validate_image,
    get_image_info, check_gpu_support, get_model_config,
    format_prompt_for_analysis, extract_findings_from_response
)


class TestMedicalAgent:
    """Test cases for the MedicalAgent class."""
    
    @pytest.fixture
    def mock_agent(self):
        """Create a mock medical agent for testing."""
        with patch('medical_agent.agent.MedicalAgent._initialize_model'):
            agent = MedicalAgent(model_variant="4b-it", use_vertex_ai=False)
            agent.model = Mock()
            agent.processor = Mock()
            return agent
    
    def test_agent_initialization(self):
        """Test agent initialization."""
        with patch('medical_agent.agent.MedicalAgent._initialize_model'):
            agent = MedicalAgent(model_variant="4b-it", use_vertex_ai=False)
            assert agent.model_variant == "4b-it"
            assert agent.use_vertex_ai == False
    
    def test_generate_report_success(self, mock_agent):
        """Test successful report generation."""
        # Mock the response generation
        mock_agent._generate_local_response = Mock(return_value="Test analysis response")
        
        # Create a temporary image file
        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp:
            tmp.write(b'fake image data')
            image_path = tmp.name
        
        try:
            result = mock_agent.generate_report(
                image_path=image_path,
                image_type=ImageType.XRAY,
                prompt="Test prompt"
            )
            
            assert result.success == True
            assert result.report is not None
            assert result.report.image_type == ImageType.XRAY
            assert result.report.report_id is not None
            
        finally:
            os.unlink(image_path)
    
    def test_generate_report_with_url(self, mock_agent):
        """Test report generation with image URL."""
        with patch('medical_agent.utils.download_image') as mock_download:
            mock_download.return_value = "/tmp/test_image.jpg"
            
            with patch('medical_agent.utils.validate_image') as mock_validate:
                mock_validate.return_value = True
                
                mock_agent._generate_local_response = Mock(return_value="Test response")
                
                result = mock_agent.generate_report(
                    image_url="https://example.com/image.jpg",
                    image_type=ImageType.XRAY
                )
                
                assert result.success == True
                mock_download.assert_called_once_with("https://example.com/image.jpg")
    
    def test_generate_report_failure(self, mock_agent):
        """Test report generation failure."""
        mock_agent._generate_local_response = Mock(side_effect=Exception("Test error"))
        
        result = mock_agent.generate_report(
            image_path="/nonexistent/image.jpg",
            image_type=ImageType.XRAY
        )
        
        assert result.success == False
        assert "Test error" in result.error_message
    
    def test_chat_functionality(self, mock_agent):
        """Test chat functionality."""
        mock_agent._generate_local_chat = Mock(return_value="Test chat response")
        
        messages = [
            ChatMessage(role="user", content="Hello")
        ]
        request = ChatRequest(messages=messages)
        
        response = mock_agent.chat(request)
        assert response == "Test chat response"
    
    def test_get_model_info(self, mock_agent):
        """Test getting model information."""
        info = mock_agent.get_model_info()
        
        assert "model_variant" in info
        assert "use_vertex_ai" in info
        assert "gpu_info" in info
        assert "config" in info


class TestModels:
    """Test cases for data models."""
    
    def test_image_type_enum(self):
        """Test ImageType enum."""
        assert ImageType.XRAY.value == "xray"
        assert ImageType.CT_SCAN.value == "ct_scan"
        assert ImageType.MRI.value == "mri"
    
    def test_severity_level_enum(self):
        """Test SeverityLevel enum."""
        assert SeverityLevel.NORMAL.value == "normal"
        assert SeverityLevel.SEVERE.value == "severe"
    
    def test_finding_model(self):
        """Test Finding model."""
        finding = Finding(
            description="Test finding",
            location="Test location",
            severity=SeverityLevel.MILD,
            confidence=0.8
        )
        
        assert finding.description == "Test finding"
        assert finding.location == "Test location"
        assert finding.severity == SeverityLevel.MILD
        assert finding.confidence == 0.8
    
    def test_medical_report_model(self):
        """Test MedicalReport model."""
        report = MedicalReport(
            report_id="test_123",
            image_type=ImageType.XRAY,
            summary="Test summary",
            clinical_impression="Test impression",
            model_used="Test model",
            processing_time=1.5,
            confidence_score=0.9
        )
        
        assert report.report_id == "test_123"
        assert report.image_type == ImageType.XRAY
        assert report.summary == "Test summary"
        assert report.confidence_score == 0.9
    
    def test_analysis_result_model(self):
        """Test AnalysisResult model."""
        result = AnalysisResult(
            success=True,
            processing_time=2.0,
            model_info={"test": "info"}
        )
        
        assert result.success == True
        assert result.processing_time == 2.0
        assert result.model_info["test"] == "info"
    
    def test_chat_message_model(self):
        """Test ChatMessage model."""
        message = ChatMessage(
            role="user",
            content="Test message"
        )
        
        assert message.role == "user"
        assert message.content == "Test message"
    
    def test_chat_request_model(self):
        """Test ChatRequest model."""
        messages = [ChatMessage(role="user", content="Test")]
        request = ChatRequest(messages=messages)
        
        assert len(request.messages) == 1
        assert request.messages[0].content == "Test"


class TestUtils:
    """Test cases for utility functions."""
    
    def test_generate_report_id(self):
        """Test report ID generation."""
        report_id = generate_report_id()
        assert report_id.startswith("report_")
        assert len(report_id) == 16  # 8 chars prefix + 8 chars hex
    
    def test_validate_image(self):
        """Test image validation."""
        # Test with non-existent file
        assert validate_image("/nonexistent/image.jpg") == False
    
    def test_get_image_info(self):
        """Test getting image information."""
        # Create a temporary image file
        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp:
            tmp.write(b'fake image data')
            image_path = tmp.name
        
        try:
            # This should fail since it's not a real image
            with pytest.raises(ValueError):
                get_image_info(image_path)
        finally:
            os.unlink(image_path)
    
    def test_check_gpu_support(self):
        """Test GPU support checking."""
        gpu_info = check_gpu_support()
        
        assert "available" in gpu_info
        assert "count" in gpu_info
        assert "current_device" in gpu_info
        assert "device_name" in gpu_info
    
    def test_get_model_config(self):
        """Test model configuration retrieval."""
        config = get_model_config()
        
        assert "model_variant" in config
        assert "hf_token" in config
        assert "google_project_id" in config
    
    def test_format_prompt_for_analysis(self):
        """Test prompt formatting."""
        prompt = format_prompt_for_analysis(
            "xray", 
            "Test prompt", 
            include_differential=True,
            include_recommendations=True
        )
        
        assert "expert medical AI assistant" in prompt
        assert "xray" in prompt
        assert "differential diagnosis" in prompt
        assert "clinical recommendations" in prompt
        assert "Test prompt" in prompt
    
    def test_extract_findings_from_response(self):
        """Test findings extraction."""
        response = """
        Summary: Test summary
        
        Finding: Test finding 1
        Finding: Test finding 2
        
        Differential Diagnosis:
        - Diagnosis 1
        - Diagnosis 2
        
        Recommendations:
        - Recommendation 1
        - Recommendation 2
        """
        
        findings = extract_findings_from_response(response)
        
        assert "summary" in findings
        assert "findings" in findings
        assert "differential_diagnosis" in findings
        assert "recommendations" in findings
        assert "confidence_score" in findings


class TestAPI:
    """Test cases for API functionality."""
    
    @pytest.fixture
    def mock_api_agent(self):
        """Create a mock agent for API testing."""
        with patch('medical_agent.api.MedicalAgent') as mock_agent_class:
            mock_agent = Mock()
            mock_agent_class.return_value = mock_agent
            yield mock_agent
    
    def test_health_check(self, client):
        """Test health check endpoint."""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
    
    def test_model_info_endpoint(self, client, mock_api_agent):
        """Test model info endpoint."""
        mock_api_agent.get_model_info.return_value = {
            "model_variant": "4b-it",
            "use_vertex_ai": False
        }
        
        response = client.get("/model-info")
        assert response.status_code == 200
        data = response.json()
        assert data["model_variant"] == "4b-it"
    
    def test_supported_image_types(self, client):
        """Test supported image types endpoint."""
        response = client.get("/supported-image-types")
        assert response.status_code == 200
        data = response.json()
        assert "image_types" in data
        assert len(data["image_types"]) > 0


@pytest.fixture
def client():
    """Create a test client for API testing."""
    from fastapi.testclient import TestClient
    from medical_agent.api import app
    
    with TestClient(app) as test_client:
        yield test_client


if __name__ == "__main__":
    pytest.main([__file__]) 