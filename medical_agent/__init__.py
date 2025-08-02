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
Medical Agent - A comprehensive medical AI agent for image analysis and report generation.
"""

from .agent import MedicalAgent
from .models import MedicalReport, AnalysisResult
from .utils import setup_logging

__version__ = "1.0.0"
__all__ = ["MedicalAgent", "MedicalReport", "AnalysisResult", "setup_logging"] 