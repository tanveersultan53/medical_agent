# Medical Agent

A comprehensive medical AI agent that can process medical images and generate detailed medical reports using advanced multimodal AI models.

## Features

- **Multimodal Analysis**: Process both medical images and text inputs
- **Medical Report Generation**: Generate detailed, structured medical reports
- **Multiple Image Types**: Support for X-rays, histopathology, CT scans, and more
- **REST API**: Easy-to-use API endpoints for integration
- **Google Cloud Integration**: Optional Vertex AI deployment support
- **Fine-tuning Capabilities**: Support for custom model fine-tuning

## Quick Start

### Installation

```bash
pip install -r requirements.txt
```

### Environment Setup

Create a `.env` file with your configuration:

```env
# Google Cloud Configuration (Optional)
GOOGLE_CLOUD_PROJECT=your-project-id
GOOGLE_CLOUD_REGION=us-central1

# Hugging Face Token (for model access)
HF_TOKEN=your-hf-token

# Model Configuration
MODEL_VARIANT=4b-it  # or 27b-text-it
```

### Basic Usage

```python
from medical_agent import MedicalAgent

# Initialize the agent
agent = MedicalAgent()

# Process an image and generate a report
report = agent.generate_report(
    image_path="path/to/xray.jpg",
    prompt="Describe this chest X-ray and identify any abnormalities"
)

print(report)
```

## API Usage

Start the API server:

```bash
python -m medical_agent.api
```

### Endpoints

- `POST /analyze`: Analyze medical images and generate reports
- `POST /chat`: Interactive chat with medical context
- `GET /health`: Health check endpoint

## Model Variants

- **4b-it**: 4B parameter instruction-tuned model (multimodal)
- **27b-text-it**: 27B parameter text-only instruction-tuned model

## License

Apache 2.0 License - See LICENSE file for details. 