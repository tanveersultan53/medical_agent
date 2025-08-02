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
Example usage of the Medical Agent.
"""

import os
import sys
from pathlib import Path

# Add the project root to the Python path
sys.path.append(str(Path(__file__).parent))

from medical_agent import MedicalAgent
from medical_agent.models import ImageType, ChatRequest, ChatMessage


def example_image_analysis():
    """Example of analyzing a medical image."""
    print("=== Medical Image Analysis Example ===")
    
    # Initialize the medical agent
    agent = MedicalAgent(model_variant="4b-it", use_vertex_ai=False)
    
    # Example X-ray image URL
    image_url = "https://upload.wikimedia.org/wikipedia/commons/c/c8/Chest_Xray_PA_3-8-2010.png"
    
    try:
        # Generate a medical report
        result = agent.generate_report(
            image_url=image_url,
            image_type=ImageType.XRAY,
            prompt="Analyze this chest X-ray and identify any abnormalities. Provide a detailed report including findings, differential diagnosis, and recommendations.",
            include_differential=True,
            include_recommendations=True
        )
        
        if result.success:
            print("✅ Analysis completed successfully!")
            print(f"📊 Processing time: {result.processing_time:.2f} seconds")
            print(f"🔍 Model used: {result.report.model_used}")
            print(f"📋 Report ID: {result.report.report_id}")
            print("\n📄 Medical Report:")
            print("=" * 50)
            print(f"Summary: {result.report.summary}")
            print(f"\nClinical Impression: {result.report.clinical_impression}")
            
            if result.report.findings:
                print(f"\nFindings ({len(result.report.findings)}):")
                for i, finding in enumerate(result.report.findings, 1):
                    print(f"  {i}. {finding.description} (Confidence: {finding.confidence:.2f})")
            
            if result.report.differential_diagnosis:
                print(f"\nDifferential Diagnosis:")
                for dx in result.report.differential_diagnosis:
                    print(f"  • {dx}")
            
            if result.report.recommendations:
                print(f"\nRecommendations:")
                for rec in result.report.recommendations:
                    print(f"  • {rec}")
            
            print(f"\nImage Quality: {result.report.image_quality}")
            print(f"Confidence Score: {result.report.confidence_score:.2f}")
            
        else:
            print("❌ Analysis failed!")
            print(f"Error: {result.error_message}")
    
    except Exception as e:
        print(f"❌ Error during analysis: {str(e)}")
    
    finally:
        # Clean up resources
        agent.cleanup()


def example_chat():
    """Example of medical chat conversation."""
    print("\n=== Medical Chat Example ===")
    
    # Initialize the medical agent
    agent = MedicalAgent(model_variant="4b-it", use_vertex_ai=False)
    
    try:
        # Create a chat request
        messages = [
            ChatMessage(
                role="system",
                content="You are an expert medical AI assistant. Provide accurate, helpful medical information while always reminding users to consult healthcare professionals for medical advice."
            ),
            ChatMessage(
                role="user",
                content="What are the common symptoms of pneumonia?"
            )
        ]
        
        request = ChatRequest(messages=messages)
        
        # Get response
        response = agent.chat(request)
        print("💬 Medical Chat:")
        print("=" * 30)
        print(f"User: What are the common symptoms of pneumonia?")
        print(f"Assistant: {response}")
        
    except Exception as e:
        print(f"❌ Error during chat: {str(e)}")
    
    finally:
        # Clean up resources
        agent.cleanup()


def example_model_info():
    """Example of getting model information."""
    print("\n=== Model Information Example ===")
    
    # Initialize the medical agent
    agent = MedicalAgent(model_variant="4b-it", use_vertex_ai=False)
    
    try:
        # Get model information
        model_info = agent.get_model_info()
        
        print("🔧 Model Information:")
        print("=" * 30)
        print(f"Model Variant: {model_info['model_variant']}")
        print(f"Using Vertex AI: {model_info['use_vertex_ai']}")
        
        gpu_info = model_info['gpu_info']
        print(f"\nGPU Information:")
        print(f"  Available: {gpu_info['available']}")
        if gpu_info['available']:
            print(f"  Device Count: {gpu_info['count']}")
            print(f"  Current Device: {gpu_info['current_device']}")
            print(f"  Device Name: {gpu_info['device_name']}")
            print(f"  bfloat16 Support: {gpu_info.get('bfloat16_support', False)}")
        
        config = model_info['config']
        print(f"\nConfiguration:")
        print(f"  Model Variant: {config['model_variant']}")
        print(f"  Use Vertex AI: {config['use_vertex_ai']}")
        
    except Exception as e:
        print(f"❌ Error getting model info: {str(e)}")
    
    finally:
        # Clean up resources
        agent.cleanup()


def main():
    """Run all examples."""
    print("🏥 Medical Agent Examples")
    print("=" * 50)
    
    # Check if HF_TOKEN is set
    if not os.getenv("HF_TOKEN"):
        print("⚠️  Warning: HF_TOKEN environment variable not set.")
        print("   Set it to your Hugging Face token for model access.")
        print("   Example: export HF_TOKEN=your_token_here")
        print()
    
    # Run examples
    example_model_info()
    example_chat()
    example_image_analysis()
    
    print("\n✅ All examples completed!")


if __name__ == "__main__":
    main() 