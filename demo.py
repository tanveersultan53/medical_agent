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
Comprehensive demo of the Medical Agent system.
"""

import os
import sys
import time
from pathlib import Path

# Add the project root to the Python path
sys.path.append(str(Path(__file__).parent))

from medical_agent import MedicalAgent
from medical_agent.models import ImageType, ChatRequest, ChatMessage, AnalysisRequest


def print_header(title):
    """Print a formatted header."""
    print("\n" + "=" * 60)
    print(f"🏥 {title}")
    print("=" * 60)


def print_section(title):
    """Print a formatted section."""
    print(f"\n📋 {title}")
    print("-" * 40)


def demo_model_info():
    """Demo model information."""
    print_header("Model Information Demo")
    
    try:
        agent = MedicalAgent(model_variant="4b-it", use_vertex_ai=False)
        info = agent.get_model_info()
        
        print(f"Model Variant: {info['model_variant']}")
        print(f"Using Vertex AI: {info['use_vertex_ai']}")
        
        gpu_info = info['gpu_info']
        print(f"\nGPU Information:")
        print(f"  Available: {gpu_info['available']}")
        if gpu_info['available']:
            print(f"  Device Count: {gpu_info['count']}")
            print(f"  Device Name: {gpu_info['device_name']}")
            print(f"  bfloat16 Support: {gpu_info.get('bfloat16_support', False)}")
        
        agent.cleanup()
        print("✅ Model info demo completed")
        
    except Exception as e:
        print(f"❌ Error in model info demo: {str(e)}")


def demo_chat():
    """Demo chat functionality."""
    print_header("Medical Chat Demo")
    
    try:
        agent = MedicalAgent(model_variant="4b-it", use_vertex_ai=False)
        
        # Example medical questions
        questions = [
            "What are the common symptoms of pneumonia?",
            "How do you differentiate between bacterial and viral infections?",
            "What are the key risk factors for cardiovascular disease?"
        ]
        
        for i, question in enumerate(questions, 1):
            print_section(f"Question {i}")
            print(f"👤 User: {question}")
            
            messages = [
                ChatMessage(
                    role="system",
                    content="You are an expert medical AI assistant. Provide accurate, helpful medical information while always reminding users to consult healthcare professionals for medical advice."
                ),
                ChatMessage(role="user", content=question)
            ]
            
            request = ChatRequest(messages=messages)
            response = agent.chat(request)
            
            print(f"🤖 Assistant: {response}")
            print()
            time.sleep(1)  # Brief pause between questions
        
        agent.cleanup()
        print("✅ Chat demo completed")
        
    except Exception as e:
        print(f"❌ Error in chat demo: {str(e)}")


def demo_image_analysis():
    """Demo image analysis functionality."""
    print_header("Medical Image Analysis Demo")
    
    try:
        agent = MedicalAgent(model_variant="4b-it", use_vertex_ai=False)
        
        # Example X-ray image URL
        image_url = "https://upload.wikimedia.org/wikipedia/commons/c/c8/Chest_Xray_PA_3-8-2010.png"
        
        print_section("X-ray Analysis")
        print(f"🔍 Analyzing X-ray image...")
        print(f"📷 Image URL: {image_url}")
        
        result = agent.generate_report(
            image_url=image_url,
            image_type=ImageType.XRAY,
            prompt="Analyze this chest X-ray for any abnormalities, including pneumonia, pleural effusion, or other lung conditions. Provide a detailed report with findings, differential diagnosis, and clinical recommendations.",
            include_differential=True,
            include_recommendations=True
        )
        
        if result.success:
            report = result.report
            print(f"\n✅ Analysis completed successfully!")
            print(f"📊 Processing time: {result.processing_time:.2f} seconds")
            print(f"🔍 Model used: {report.model_used}")
            print(f"📋 Report ID: {report.report_id}")
            print(f"🎯 Confidence score: {report.confidence_score:.2f}")
            
            print(f"\n📄 SUMMARY")
            print(report.summary)
            
            print(f"\n🔍 CLINICAL IMPRESSION")
            print(report.clinical_impression)
            
            if report.findings:
                print(f"\n🔬 FINDINGS ({len(report.findings)})")
                for i, finding in enumerate(report.findings, 1):
                    print(f"{i}. {finding.description}")
                    print(f"   Severity: {finding.severity.value}")
                    print(f"   Confidence: {finding.confidence:.2f}")
                    if finding.location:
                        print(f"   Location: {finding.location}")
                    print()
            
            if report.differential_diagnosis:
                print(f"\n🏥 DIFFERENTIAL DIAGNOSIS")
                for dx in report.differential_diagnosis:
                    print(f"• {dx}")
            
            if report.recommendations:
                print(f"\n💡 RECOMMENDATIONS")
                for rec in report.recommendations:
                    print(f"• {rec}")
            
            print(f"\n📊 TECHNICAL DETAILS")
            print(f"Image Quality: {report.image_quality}")
            
            if report.limitations:
                print(f"\n⚠️  LIMITATIONS")
                for limitation in report.limitations:
                    print(f"• {limitation}")
        else:
            print(f"❌ Analysis failed: {result.error_message}")
        
        agent.cleanup()
        print("✅ Image analysis demo completed")
        
    except Exception as e:
        print(f"❌ Error in image analysis demo: {str(e)}")


def demo_api_endpoints():
    """Demo API endpoint usage."""
    print_header("API Endpoints Demo")
    
    print_section("Available Endpoints")
    endpoints = [
        ("GET /health", "Health check endpoint"),
        ("GET /model-info", "Get model information"),
        ("GET /supported-image-types", "Get supported image types"),
        ("POST /analyze", "Analyze medical image"),
        ("POST /analyze-upload", "Upload and analyze image"),
        ("POST /chat", "Medical chat conversation"),
        ("POST /chat-simple", "Simple text chat"),
        ("GET /reports/{report_id}", "Get specific report")
    ]
    
    for endpoint, description in endpoints:
        print(f"🔗 {endpoint}")
        print(f"   {description}")
    
    print_section("Example API Usage")
    print("""
# Start the API server
python -m medical_agent.api

# Health check
curl http://localhost:8000/health

# Analyze image
curl -X POST "http://localhost:8000/analyze" \\
  -H "Content-Type: application/json" \\
  -d '{
    "image_url": "https://example.com/xray.jpg",
    "image_type": "xray",
    "prompt": "Analyze this chest X-ray"
  }'

# Chat
curl -X POST "http://localhost:8000/chat" \\
  -H "Content-Type: application/json" \\
  -d '{
    "messages": [
      {"role": "user", "content": "What are the symptoms of pneumonia?"}
    ]
  }'
    """)
    
    print("✅ API endpoints demo completed")


def demo_cli_usage():
    """Demo CLI usage."""
    print_header("CLI Usage Demo")
    
    print_section("Available Commands")
    commands = [
        ("analyze", "Analyze medical images"),
        ("chat", "Interactive medical chat"),
        ("info", "Show model information"),
        ("api", "Start API server")
    ]
    
    for command, description in commands:
        print(f"🔧 {command}")
        print(f"   {description}")
    
    print_section("Example CLI Usage")
    print("""
# Analyze an image
medical_agent_cli.py analyze \\
  --image-path xray.jpg \\
  --image-type xray \\
  --prompt "Analyze this chest X-ray for abnormalities"

# Interactive chat
medical_agent_cli.py chat --model-variant 4b-it

# Get model info
medical_agent_cli.py info --output-format json

# Start API server
medical_agent_cli.py api --port 8000
    """)
    
    print("✅ CLI usage demo completed")


def demo_fine_tuning():
    """Demo fine-tuning capabilities."""
    print_header("Fine-tuning Demo")
    
    print_section("Fine-tuning Features")
    features = [
        "LoRA (Low-Rank Adaptation) for efficient fine-tuning",
        "Support for custom medical datasets",
        "4-bit quantization for memory efficiency",
        "Gradient checkpointing for large models",
        "TensorBoard integration for training monitoring",
        "Hugging Face Hub integration for model sharing"
    ]
    
    for feature in features:
        print(f"✅ {feature}")
    
    print_section("Example Fine-tuning")
    print("""
from medical_agent.finetune import run_finetuning

# Run fine-tuning with default settings
run_finetuning(
    dataset_path="./CRC-VAL-HE-7K",
    model_variant="4b-it",
    output_dir="./medgemma-finetuned",
    num_epochs=1,
    learning_rate=2e-4
)
    """)
    
    print("✅ Fine-tuning demo completed")


def demo_supported_features():
    """Demo supported features."""
    print_header("Supported Features Demo")
    
    print_section("Image Types")
    image_types = [
        ("XRAY", "Chest X-rays, bone X-rays"),
        ("CT_SCAN", "Computed tomography scans"),
        ("MRI", "Magnetic resonance imaging"),
        ("HISTOPATHOLOGY", "Tissue pathology slides"),
        ("ULTRASOUND", "Ultrasound images"),
        ("ENDOSCOPY", "Endoscopic images"),
        ("OTHER", "Other medical images")
    ]
    
    for img_type, description in image_types:
        print(f"🔬 {img_type.value.upper()}")
        print(f"   {description}")
    
    print_section("Model Variants")
    variants = [
        ("4b-it", "4B parameter instruction-tuned model (multimodal)"),
        ("27b-text-it", "27B parameter text-only instruction-tuned model")
    ]
    
    for variant, description in variants:
        print(f"🤖 {variant}")
        print(f"   {description}")
    
    print_section("Deployment Options")
    deployments = [
        ("Local", "Run on your own hardware with GPU support"),
        ("Vertex AI", "Google Cloud Vertex AI deployment")
    ]
    
    for deployment, description in deployments:
        print(f"☁️  {deployment}")
        print(f"   {description}")
    
    print("✅ Supported features demo completed")


def main():
    """Run the comprehensive demo."""
    print_header("Medical Agent Comprehensive Demo")
    print("This demo showcases all features of the Medical Agent system.")
    
    # Check environment
    print_section("Environment Check")
    if not os.getenv("HF_TOKEN"):
        print("⚠️  Warning: HF_TOKEN environment variable not set.")
        print("   Set it to your Hugging Face token for model access.")
        print("   Example: export HF_TOKEN=your_token_here")
    else:
        print("✅ HF_TOKEN is set")
    
    # Run demos
    demos = [
        ("Model Information", demo_model_info),
        ("Medical Chat", demo_chat),
        ("Image Analysis", demo_image_analysis),
        ("API Endpoints", demo_api_endpoints),
        ("CLI Usage", demo_cli_usage),
        ("Fine-tuning", demo_fine_tuning),
        ("Supported Features", demo_supported_features)
    ]
    
    for demo_name, demo_func in demos:
        try:
            demo_func()
        except Exception as e:
            print(f"❌ Error in {demo_name} demo: {str(e)}")
    
    print_header("Demo Complete")
    print("🎉 All demos completed!")
    print("\nNext steps:")
    print("1. Set up your environment variables")
    print("2. Try the example.py script for hands-on experience")
    print("3. Start the API server: python -m medical_agent.api")
    print("4. Use the CLI: medical_agent_cli.py --help")
    print("5. Check the documentation in docs/USAGE.md")


if __name__ == "__main__":
    main() 