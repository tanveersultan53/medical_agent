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
FastAPI REST API for the Medical Agent.
"""

import os
import logging
from typing import Optional
from pathlib import Path

from fastapi import FastAPI, File, UploadFile, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import uvicorn

from .agent import MedicalAgent
from .models import (
    AnalysisRequest, AnalysisResult, ChatRequest, ChatMessage,
    ImageType, MedicalReport
)
from .utils import setup_logging, get_model_config


# Initialize FastAPI app
app = FastAPI(
    title="Medical Agent API",
    description="A comprehensive medical AI agent for image analysis and report generation",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global agent instance
agent: Optional[MedicalAgent] = None
logger = setup_logging()


def get_agent() -> MedicalAgent:
    """Get or create the medical agent instance."""
    global agent
    if agent is None:
        config = get_model_config()
        agent = MedicalAgent(
            model_variant=config["model_variant"],
            use_vertex_ai=config["use_vertex_ai"]
        )
    return agent


@app.on_event("startup")
async def startup_event():
    """Initialize the medical agent on startup."""
    global agent
    try:
        config = get_model_config()
        agent = MedicalAgent(
            model_variant=config["model_variant"],
            use_vertex_ai=config["use_vertex_ai"]
        )
        logger.info("Medical Agent initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize Medical Agent: {str(e)}")
        raise


@app.on_event("shutdown")
async def shutdown_event():
    """Clean up resources on shutdown."""
    global agent
    if agent:
        agent.cleanup()
        logger.info("Medical Agent cleaned up")


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "service": "Medical Agent API",
        "version": "1.0.0"
    }


@app.get("/model-info")
async def get_model_info():
    """Get information about the loaded model."""
    try:
        agent = get_agent()
        return agent.get_model_info()
    except Exception as e:
        logger.error(f"Failed to get model info: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/analyze", response_model=AnalysisResult)
async def analyze_image(
    request: AnalysisRequest,
    agent: MedicalAgent = Depends(get_agent)
):
    """
    Analyze a medical image and generate a report.
    
    This endpoint accepts either a local image path or an image URL,
    along with analysis parameters, and returns a comprehensive medical report.
    """
    try:
        result = agent.generate_report(
            image_path=request.image_path,
            image_url=request.image_url,
            image_type=request.image_type,
            prompt=request.prompt,
            include_differential=request.include_differential,
            include_recommendations=request.include_recommendations
        )
        
        return result
        
    except Exception as e:
        logger.error(f"Analysis failed: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/analyze-upload", response_model=AnalysisResult)
async def analyze_uploaded_image(
    file: UploadFile = File(...),
    image_type: ImageType = ImageType.XRAY,
    prompt: str = "Analyze this medical image and provide a comprehensive report",
    include_differential: bool = True,
    include_recommendations: bool = True,
    agent: MedicalAgent = Depends(get_agent)
):
    """
    Analyze an uploaded medical image and generate a report.
    
    This endpoint accepts a file upload and returns a comprehensive medical report.
    """
    try:
        # Validate file type
        if not file.content_type.startswith('image/'):
            raise HTTPException(
                status_code=400,
                detail="File must be an image"
            )
        
        # Save uploaded file
        upload_dir = Path("uploads")
        upload_dir.mkdir(exist_ok=True)
        
        file_path = upload_dir / f"{file.filename}"
        with open(file_path, "wb") as buffer:
            content = await file.read()
            buffer.write(content)
        
        # Generate report
        result = agent.generate_report(
            image_path=str(file_path),
            image_type=image_type,
            prompt=prompt,
            include_differential=include_differential,
            include_recommendations=include_recommendations
        )
        
        return result
        
    except Exception as e:
        logger.error(f"Upload analysis failed: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/chat")
async def chat(
    request: ChatRequest,
    agent: MedicalAgent = Depends(get_agent)
):
    """
    Generate a chat response for medical conversation.
    
    This endpoint accepts a conversation history and returns an AI-generated response.
    """
    try:
        response = agent.chat(request)
        return {
            "response": response,
            "timestamp": "2025-01-01T00:00:00Z"  # In practice, use actual timestamp
        }
        
    except Exception as e:
        logger.error(f"Chat failed: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/chat-simple")
async def chat_simple(
    message: str,
    system_prompt: Optional[str] = None,
    agent: MedicalAgent = Depends(get_agent)
):
    """
    Simple chat endpoint for text-only conversations.
    """
    try:
        messages = [
            ChatMessage(role="user", content=message)
        ]
        
        if system_prompt:
            messages.insert(0, ChatMessage(role="system", content=system_prompt))
        
        request = ChatRequest(messages=messages)
        response = agent.chat(request)
        
        return {
            "response": response,
            "timestamp": "2025-01-01T00:00:00Z"
        }
        
    except Exception as e:
        logger.error(f"Simple chat failed: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/reports/{report_id}")
async def get_report(report_id: str):
    """
    Get a specific medical report by ID.
    
    This endpoint retrieves a previously generated medical report.
    """
    # In practice, you'd store reports in a database
    # For now, we'll return a placeholder
    return {
        "report_id": report_id,
        "status": "not_found",
        "message": "Report storage not implemented"
    }


@app.get("/supported-image-types")
async def get_supported_image_types():
    """Get list of supported medical image types."""
    return {
        "image_types": [
            {"value": img_type.value, "name": img_type.name}
            for img_type in ImageType
        ]
    }


@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Global exception handler."""
    logger.error(f"Unhandled exception: {str(exc)}")
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error"}
    )


def run_api(host: str = "0.0.0.0", port: int = 8000, reload: bool = False):
    """Run the API server."""
    uvicorn.run(
        "medical_agent.api:app",
        host=host,
        port=port,
        reload=reload,
        log_level="info"
    )


if __name__ == "__main__":
    run_api() 