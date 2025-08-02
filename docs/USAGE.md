# Medical Agent Usage Guide

This guide provides comprehensive instructions for using the Medical Agent for medical image analysis and report generation.

## Table of Contents

1. [Installation](#installation)
2. [Quick Start](#quick-start)
3. [Configuration](#configuration)
4. [API Usage](#api-usage)
5. [CLI Usage](#cli-usage)
6. [Fine-tuning](#fine-tuning)
7. [Examples](#examples)
8. [Troubleshooting](#troubleshooting)

## Installation

### Prerequisites

- Python 3.8 or higher
- CUDA-compatible GPU (recommended for local inference)
- Hugging Face account and token

### Install Dependencies

```bash
# Clone the repository
git clone https://github.com/your-org/medical-agent.git
cd medical-agent

# Install dependencies
pip install -r requirements.txt

# Install the package in development mode
pip install -e .
```

### Environment Setup

1. Copy the example environment file:
```bash
cp env.example .env
```

2. Edit `.env` with your configuration:
```env
# Required: Hugging Face token
HF_TOKEN=your_huggingface_token_here

# Optional: Google Cloud configuration for Vertex AI
GOOGLE_CLOUD_PROJECT=your_project_id
GOOGLE_CLOUD_REGION=us-central1
USE_VERTEX_AI=false
```

## Quick Start

### Basic Image Analysis

```python
from medical_agent import MedicalAgent
from medical_agent.models import ImageType

# Initialize the agent
agent = MedicalAgent(model_variant="4b-it")

# Analyze an image
result = agent.generate_report(
    image_path="path/to/xray.jpg",
    image_type=ImageType.XRAY,
    prompt="Analyze this chest X-ray for abnormalities"
)

if result.success:
    print(f"Report ID: {result.report.report_id}")
    print(f"Summary: {result.report.summary}")
    print(f"Findings: {len(result.report.findings)}")
else:
    print(f"Error: {result.error_message}")
```

### Chat Interface

```python
from medical_agent.models import ChatRequest, ChatMessage

# Create a chat request
messages = [
    ChatMessage(role="user", content="What are the symptoms of pneumonia?")
]
request = ChatRequest(messages=messages)

# Get response
response = agent.chat(request)
print(response)
```

## Configuration

### Model Variants

- **4b-it**: 4B parameter instruction-tuned model (multimodal)
- **27b-text-it**: 27B parameter text-only instruction-tuned model

### Deployment Options

#### Local Deployment (Default)
```python
agent = MedicalAgent(
    model_variant="4b-it",
    use_vertex_ai=False
)
```

#### Vertex AI Deployment
```python
agent = MedicalAgent(
    model_variant="4b-it",
    use_vertex_ai=True
)
```

**Note**: Vertex AI deployment requires:
- Google Cloud project with billing enabled
- Vertex AI API enabled
- Proper IAM permissions
- Deployed MedGemma endpoint

## API Usage

### Start the API Server

```bash
# Using the CLI
medical_agent_cli.py api --port 8000

# Or directly
python -m medical_agent.api
```

### API Endpoints

#### Health Check
```bash
curl http://localhost:8000/health
```

#### Analyze Image
```bash
curl -X POST "http://localhost:8000/analyze" \
  -H "Content-Type: application/json" \
  -d '{
    "image_url": "https://example.com/xray.jpg",
    "image_type": "xray",
    "prompt": "Analyze this chest X-ray"
  }'
```

#### Upload and Analyze
```bash
curl -X POST "http://localhost:8000/analyze-upload" \
  -F "file=@xray.jpg" \
  -F "image_type=xray" \
  -F "prompt=Analyze this chest X-ray"
```

#### Chat
```bash
curl -X POST "http://localhost:8000/chat" \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {"role": "user", "content": "What are the symptoms of pneumonia?"}
    ]
  }'
```

### API Documentation

Once the server is running, visit:
- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

## CLI Usage

### Analyze Image
```bash
# Analyze local image
medical_agent_cli.py analyze \
  --image-path xray.jpg \
  --image-type xray \
  --prompt "Analyze this chest X-ray for abnormalities"

# Analyze image from URL
medical_agent_cli.py analyze \
  --image-url "https://example.com/xray.jpg" \
  --image-type xray

# Output as JSON
medical_agent_cli.py analyze \
  --image-path xray.jpg \
  --output-format json
```

### Interactive Chat
```bash
# Start chat session
medical_agent_cli.py chat --model-variant 4b-it

# With custom system prompt
medical_agent_cli.py chat \
  --system-prompt "You are an expert radiologist."
```

### Model Information
```bash
# Get model info
medical_agent_cli.py info

# Get model info as JSON
medical_agent_cli.py info --output-format json
```

### Start API Server
```bash
# Start on default port
medical_agent_cli.py api

# Start on custom port
medical_agent_cli.py api --port 8080

# Enable auto-reload
medical_agent_cli.py api --reload
```

## Fine-tuning

### Prepare Dataset

1. Download a medical image dataset (e.g., CRC-VAL-HE-7K):
```bash
wget "https://zenodo.org/records/1214456/files/CRC-VAL-HE-7K.zip"
unzip CRC-VAL-HE-7K.zip
```

2. Run fine-tuning:
```python
from medical_agent.finetune import run_finetuning

run_finetuning(
    dataset_path="./CRC-VAL-HE-7K",
    model_variant="4b-it",
    output_dir="./medgemma-finetuned",
    num_epochs=1,
    learning_rate=2e-4
)
```

### Custom Fine-tuning

```python
from medical_agent.finetune import MedicalAgentFineTuner

# Initialize fine-tuner
fine_tuner = MedicalAgentFineTuner(model_variant="4b-it")

# Set up model
fine_tuner.setup_model()

# Configure LoRA
fine_tuner.setup_lora_config(r=16, lora_alpha=16)

# Configure training
fine_tuner.setup_training_config(
    output_dir="custom-finetuned",
    num_train_epochs=2,
    learning_rate=1e-4
)

# Prepare dataset
data = fine_tuner.prepare_dataset("./dataset")
formatted_data = fine_tuner.format_data_for_training(data)

# Set up trainer
fine_tuner.setup_trainer(
    train_dataset=formatted_data["train"],
    eval_dataset=formatted_data["validation"]
)

# Train
fine_tuner.train()

# Save model
fine_tuner.save_model("custom-model")
```

## Examples

### X-ray Analysis
```python
from medical_agent import MedicalAgent
from medical_agent.models import ImageType

agent = MedicalAgent()

result = agent.generate_report(
    image_url="https://upload.wikimedia.org/wikipedia/commons/c/c8/Chest_Xray_PA_3-8-2010.png",
    image_type=ImageType.XRAY,
    prompt="Analyze this chest X-ray for any abnormalities, including pneumonia, pleural effusion, or other lung conditions. Provide a detailed report with findings, differential diagnosis, and clinical recommendations."
)

if result.success:
    report = result.report
    print(f"Report ID: {report.report_id}")
    print(f"Processing Time: {report.processing_time:.2f}s")
    print(f"Confidence: {report.confidence_score:.2f}")
    print(f"\nSummary: {report.summary}")
    print(f"\nClinical Impression: {report.clinical_impression}")
    
    if report.findings:
        print(f"\nFindings:")
        for finding in report.findings:
            print(f"- {finding.description} (Confidence: {finding.confidence:.2f})")
    
    if report.differential_diagnosis:
        print(f"\nDifferential Diagnosis:")
        for dx in report.differential_diagnosis:
            print(f"- {dx}")
    
    if report.recommendations:
        print(f"\nRecommendations:")
        for rec in report.recommendations:
            print(f"- {rec}")
```

### Histopathology Analysis
```python
result = agent.generate_report(
    image_path="path/to/histopathology.jpg",
    image_type=ImageType.HISTOPATHOLOGY,
    prompt="Analyze this histopathology image and identify the tissue type. Classify any abnormalities and provide a detailed pathological assessment."
)
```

### Medical Chat
```python
messages = [
    ChatMessage(
        role="system",
        content="You are an expert medical AI assistant. Provide accurate, helpful medical information while always reminding users to consult healthcare professionals for medical advice."
    ),
    ChatMessage(
        role="user",
        content="What are the common symptoms and treatment options for diabetes?"
    )
]

request = ChatRequest(messages=messages)
response = agent.chat(request)
print(response)
```

## Troubleshooting

### Common Issues

#### 1. GPU Memory Issues
**Problem**: CUDA out of memory errors
**Solution**: 
- Use smaller model variant (4b-it instead of 27b-text-it)
- Enable gradient checkpointing
- Reduce batch size
- Use CPU inference (slower but no GPU required)

#### 2. Model Loading Failures
**Problem**: Failed to load model from Hugging Face
**Solution**:
- Verify HF_TOKEN is set correctly
- Check internet connection
- Ensure sufficient disk space
- Try different model variant

#### 3. Vertex AI Connection Issues
**Problem**: Cannot connect to Vertex AI endpoint
**Solution**:
- Verify Google Cloud credentials
- Check project ID and region
- Ensure Vertex AI API is enabled
- Verify endpoint ID is correct

#### 4. Image Processing Errors
**Problem**: Invalid image format or corrupted files
**Solution**:
- Ensure image is in supported format (JPEG, PNG)
- Check file integrity
- Verify image file exists and is readable
- Try different image

### Performance Optimization

#### For Local Inference
```python
# Use 4-bit quantization for memory efficiency
agent = MedicalAgent(model_variant="4b-it")

# Enable gradient checkpointing
# (handled automatically in the implementation)

# Use appropriate batch sizes
# (configured automatically based on GPU memory)
```

#### For Vertex AI
```python
# Use dedicated endpoints for better performance
agent = MedicalAgent(
    model_variant="4b-it",
    use_vertex_ai=True
)
```

### Logging

Enable detailed logging:
```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

### Debug Mode

Run with debug information:
```bash
# CLI with debug
medical_agent_cli.py analyze --image-path xray.jpg --output-format json

# API with debug
medical_agent_cli.py api --reload
```

## Support

For issues and questions:
1. Check the troubleshooting section above
2. Review the API documentation at `/docs`
3. Check the logs for detailed error messages
4. Open an issue on GitHub with:
   - Error message
   - System information
   - Steps to reproduce
   - Model variant and configuration used

## License

This project is licensed under the Apache 2.0 License. See the LICENSE file for details. 