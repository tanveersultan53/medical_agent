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
Command-line interface for the Medical Agent.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

from medical_agent import MedicalAgent
from medical_agent.models import ImageType, ChatRequest, ChatMessage
from medical_agent.api import run_api


def analyze_image(args):
    """Analyze a medical image and generate a report."""
    try:
        # Initialize agent
        agent = MedicalAgent(
            model_variant=args.model_variant,
            use_vertex_ai=args.use_vertex_ai
        )
        
        # Generate report
        result = agent.generate_report(
            image_path=args.image_path,
            image_url=args.image_url,
            image_type=ImageType(args.image_type),
            prompt=args.prompt,
            include_differential=args.include_differential,
            include_recommendations=args.include_recommendations
        )
        
        if result.success:
            # Output format
            if args.output_format == "json":
                print(json.dumps(result.dict(), indent=2, default=str))
            else:
                print_report_text(result.report)
        else:
            print(f"❌ Analysis failed: {result.error_message}")
            sys.exit(1)
            
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        sys.exit(1)
    finally:
        if 'agent' in locals():
            agent.cleanup()


def chat(args):
    """Start an interactive chat session."""
    try:
        # Initialize agent
        agent = MedicalAgent(
            model_variant=args.model_variant,
            use_vertex_ai=args.use_vertex_ai
        )
        
        print("💬 Medical Agent Chat")
        print("Type 'quit' to exit")
        print("=" * 40)
        
        messages = []
        if args.system_prompt:
            messages.append(ChatMessage(role="system", content=args.system_prompt))
        
        while True:
            try:
                user_input = input("\n👤 You: ").strip()
                
                if user_input.lower() in ['quit', 'exit', 'q']:
                    break
                
                if not user_input:
                    continue
                
                # Add user message
                messages.append(ChatMessage(role="user", content=user_input))
                
                # Create request
                request = ChatRequest(messages=messages)
                
                # Get response
                response = agent.chat(request)
                
                # Add assistant response
                messages.append(ChatMessage(role="assistant", content=response))
                
                print(f"🤖 Assistant: {response}")
                
            except KeyboardInterrupt:
                print("\n👋 Goodbye!")
                break
            except Exception as e:
                print(f"❌ Error: {str(e)}")
                
    except Exception as e:
        print(f"❌ Error initializing chat: {str(e)}")
        sys.exit(1)
    finally:
        if 'agent' in locals():
            agent.cleanup()


def model_info(args):
    """Display model information."""
    try:
        agent = MedicalAgent(
            model_variant=args.model_variant,
            use_vertex_ai=args.use_vertex_ai
        )
        
        info = agent.get_model_info()
        
        if args.output_format == "json":
            print(json.dumps(info, indent=2, default=str))
        else:
            print_model_info_text(info)
            
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        sys.exit(1)
    finally:
        if 'agent' in locals():
            agent.cleanup()


def start_api(args):
    """Start the API server."""
    print(f"🚀 Starting Medical Agent API on {args.host}:{args.port}")
    run_api(host=args.host, port=args.port, reload=args.reload)


def print_report_text(report):
    """Print a formatted medical report."""
    print("\n" + "=" * 60)
    print("📋 MEDICAL REPORT")
    print("=" * 60)
    print(f"Report ID: {report.report_id}")
    print(f"Timestamp: {report.timestamp}")
    print(f"Image Type: {report.image_type.value}")
    print(f"Model Used: {report.model_used}")
    print(f"Processing Time: {report.processing_time:.2f} seconds")
    print(f"Confidence Score: {report.confidence_score:.2f}")
    
    print(f"\n📄 SUMMARY")
    print("-" * 30)
    print(report.summary)
    
    print(f"\n🔍 CLINICAL IMPRESSION")
    print("-" * 30)
    print(report.clinical_impression)
    
    if report.findings:
        print(f"\n🔬 FINDINGS ({len(report.findings)})")
        print("-" * 30)
        for i, finding in enumerate(report.findings, 1):
            print(f"{i}. {finding.description}")
            print(f"   Severity: {finding.severity.value}")
            print(f"   Confidence: {finding.confidence:.2f}")
            if finding.location:
                print(f"   Location: {finding.location}")
            if finding.recommendations:
                print(f"   Recommendations: {', '.join(finding.recommendations)}")
            print()
    
    if report.differential_diagnosis:
        print(f"\n🏥 DIFFERENTIAL DIAGNOSIS")
        print("-" * 30)
        for dx in report.differential_diagnosis:
            print(f"• {dx}")
    
    if report.recommendations:
        print(f"\n💡 RECOMMENDATIONS")
        print("-" * 30)
        for rec in report.recommendations:
            print(f"• {rec}")
    
    print(f"\n📊 TECHNICAL DETAILS")
    print("-" * 30)
    print(f"Image Quality: {report.image_quality}")
    
    if report.limitations:
        print(f"\n⚠️  LIMITATIONS")
        print("-" * 30)
        for limitation in report.limitations:
            print(f"• {limitation}")
    
    print("=" * 60)


def print_model_info_text(info):
    """Print formatted model information."""
    print("\n" + "=" * 50)
    print("🔧 MODEL INFORMATION")
    print("=" * 50)
    
    print(f"Model Variant: {info['model_variant']}")
    print(f"Using Vertex AI: {info['use_vertex_ai']}")
    
    gpu_info = info['gpu_info']
    print(f"\n💻 GPU INFORMATION")
    print("-" * 20)
    print(f"Available: {gpu_info['available']}")
    if gpu_info['available']:
        print(f"Device Count: {gpu_info['count']}")
        print(f"Current Device: {gpu_info['current_device']}")
        print(f"Device Name: {gpu_info['device_name']}")
        print(f"bfloat16 Support: {gpu_info.get('bfloat16_support', False)}")
        print(f"Memory Allocated: {gpu_info['memory_allocated'] / 1024**3:.2f} GB")
        print(f"Memory Reserved: {gpu_info['memory_reserved'] / 1024**3:.2f} GB")
    
    config = info['config']
    print(f"\n⚙️  CONFIGURATION")
    print("-" * 20)
    for key, value in config.items():
        if key != 'hf_token':  # Don't show sensitive info
            print(f"{key}: {value}")
    
    print("=" * 50)


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Medical Agent CLI - Analyze medical images and generate reports",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Analyze an image
  medical_agent_cli.py analyze --image-path xray.jpg --image-type xray
  
  # Chat with the agent
  medical_agent_cli.py chat --model-variant 4b-it
  
  # Start API server
  medical_agent_cli.py api --port 8000
  
  # Get model info
  medical_agent_cli.py info --output-format json
        """
    )
    
    # Global arguments
    parser.add_argument(
        "--model-variant",
        choices=["4b-it", "27b-text-it"],
        default="4b-it",
        help="Model variant to use"
    )
    parser.add_argument(
        "--use-vertex-ai",
        action="store_true",
        help="Use Vertex AI deployment instead of local model"
    )
    parser.add_argument(
        "--output-format",
        choices=["text", "json"],
        default="text",
        help="Output format for results"
    )
    
    # Subparsers
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # Analyze command
    analyze_parser = subparsers.add_parser("analyze", help="Analyze a medical image")
    analyze_parser.add_argument("--image-path", help="Path to local image file")
    analyze_parser.add_argument("--image-url", help="URL to image")
    analyze_parser.add_argument(
        "--image-type",
        choices=[t.value for t in ImageType],
        default="xray",
        help="Type of medical image"
    )
    analyze_parser.add_argument(
        "--prompt",
        default="Analyze this medical image and provide a comprehensive report",
        help="Analysis prompt"
    )
    analyze_parser.add_argument(
        "--include-differential",
        action="store_true",
        default=True,
        help="Include differential diagnosis"
    )
    analyze_parser.add_argument(
        "--include-recommendations",
        action="store_true",
        default=True,
        help="Include clinical recommendations"
    )
    analyze_parser.set_defaults(func=analyze_image)
    
    # Chat command
    chat_parser = subparsers.add_parser("chat", help="Start interactive chat")
    chat_parser.add_argument(
        "--system-prompt",
        help="System prompt for the chat session"
    )
    chat_parser.set_defaults(func=chat)
    
    # Info command
    info_parser = subparsers.add_parser("info", help="Show model information")
    info_parser.set_defaults(func=model_info)
    
    # API command
    api_parser = subparsers.add_parser("api", help="Start API server")
    api_parser.add_argument("--host", default="0.0.0.0", help="Host to bind to")
    api_parser.add_argument("--port", type=int, default=8000, help="Port to bind to")
    api_parser.add_argument("--reload", action="store_true", help="Enable auto-reload")
    api_parser.set_defaults(func=start_api)
    
    # Parse arguments
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        sys.exit(1)
    
    # Validate analyze command
    if args.command == "analyze":
        if not args.image_path and not args.image_url:
            print("❌ Error: Either --image-path or --image-url must be provided")
            sys.exit(1)
    
    # Run the command
    args.func(args)


if __name__ == "__main__":
    main() 