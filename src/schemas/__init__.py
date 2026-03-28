"""
Data validation schemas for the recruitment system.

Contains Pydantic models for:
- Resume data structure (ResumeSchema)
- Weight assignments (WeightSchema)

Author: Hassam Kafeel
"""

from .resume_schema import ResumeSchema
from .weight_schema import WeightSchema

__all__ = ["ResumeSchema", "WeightSchema"]