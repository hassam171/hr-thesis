"""
Weight assignment schema for resume scoring.

This schema validates that weights assigned to resume sections:
- Are within valid ranges (as per thesis Table 3, Page 16)
- Sum to exactly 10.0 (normalized scoring)
- Follow the 5-section structure

Sections:
1. basic_info: Contact information and presentation (0.5-1.5)
2. skills: Technical skills, certifications, competencies (2.0-4.0)
3. experience: Work experience, projects, research (2.0-5.0)
4. education: Academic qualifications (1.0-3.0)
5. self_evaluation: Self-description, objectives, summary (0.5-1.5)

Author: Hassam Kafeel
Thesis: Multi-Agent HR Recruitment System
Supervisor: Dr. Sumaira Kausar
University: Bahria University Islamabad
"""

from pydantic import BaseModel, Field, model_validator
from typing import Dict


class WeightSchema(BaseModel):
    """
    Dynamic weight assignment for resume sections.

    Based on Thesis Proposal Table 3 (Page 16):
    All weights are dynamic based on job description, but must:
    - Stay within defined ranges per section
    - Always sum to exactly 10.0 (normalized)

    Example Usage:
        >>> from src.schemas.weight_schema import WeightSchema
        >>> weights = WeightSchema(
        ...     basic_info=1.0,
        ...     skills=4.0,
        ...     experience=3.5,
        ...     education=1.0,
        ...     self_evaluation=0.5
        ... )
        >>> print(weights.to_dict())
        {'basic_info': 1.0, 'skills': 4.0, ...}
    """

    basic_info: float = Field(
        default=1.0,
        ge=0.5,
        le=1.5,
        description=(
            "Weight for basic information section. "
            "Includes: name, contact details, LinkedIn, presentation quality. "
            "Range: 0.5-1.5. Default: 1.0"
        )
    )

    skills: float = Field(
        default=2.0,
        ge=2.0,
        le=4.0,
        description=(
            "Weight for skills and specialties section. "
            "Includes: technical skills, soft skills, certifications, competencies. "
            "Range: 2.0-4.0. "
            "Technical roles typically get higher weights (3.5-4.0). "
            "Default: 2.0"
        )
    )

    experience: float = Field(
        default=4.0,
        ge=2.0,
        le=5.0,
        description=(
            "Weight for experience section. "
            "Includes: work experience, projects, research, publications. "
            "Range: 2.0-5.0. "
            "Senior roles typically get higher weights (4.0-5.0). "
            "Entry-level roles get lower weights (2.0-2.5). "
            "Default: 4.0"
        )
    )

    education: float = Field(
        default=2.0,
        ge=1.0,
        le=3.0,
        description=(
            "Weight for educational background section. "
            "Includes: degrees, universities, academic achievements. "
            "Range: 1.0-3.0. "
            "PhD-required roles get higher weights (2.5-3.0). "
            "No-degree-required roles get minimum weight (1.0). "
            "Default: 2.0"
        )
    )

    self_evaluation: float = Field(
        default=1.0,
        ge=0.5,
        le=1.5,
        description=(
            "Weight for self-evaluation section. "
            "Includes: career summary, objectives, self-description, interests. "
            "Range: 0.5-1.5. "
            "Remote roles typically get higher weights (1.0-1.5). "
            "Default: 1.0"
        )
    )

    @model_validator(mode='after')
    def validate_total_equals_ten(self):
        """
        Ensure all weights sum to exactly 10.0.

        This maintains normalized scoring across all job descriptions.
        Allows 0.01 tolerance for floating-point precision errors.

        Raises:
            ValueError: If weights don't sum to 10.0 (±0.01 tolerance)

        Example:
            >>> weights = WeightSchema(
            ...     basic_info=2.0,
            ...     skills=3.0,
            ...     experience=3.0,
            ...     education=2.0,
            ...     self_evaluation=1.0
            ... )
            # Total = 11.0
            # Raises: ValueError
        """
        total = (
            self.basic_info +
            self.skills +
            self.experience +
            self.education +
            self.self_evaluation
        )

        # Allow small floating-point errors (0.01 tolerance)
        if abs(total - 10.0) > 0.01:
            raise ValueError(
                f"Weights must sum to 10.0, got {total:.3f}. "
                f"Current distribution: "
                f"basic_info={self.basic_info}, "
                f"skills={self.skills}, "
                f"experience={self.experience}, "
                f"education={self.education}, "
                f"self_evaluation={self.self_evaluation}"
            )

        return self

    def to_dict(self) -> Dict[str, float]:
        """
        Convert weights to dictionary.

        Returns:
            Dict[str, float]: Dictionary mapping section names to weights

        Example:
            >>> weights = WeightSchema()
            >>> weights.to_dict()
            {
                'basic_info': 1.0,
                'skills': 2.0,
                'experience': 4.0,
                'education': 2.0,
                'self_evaluation': 1.0
            }
        """
        return {
            "basic_info": self.basic_info,
            "skills": self.skills,
            "experience": self.experience,
            "education": self.education,
            "self_evaluation": self.self_evaluation
        }

    def get_section_weight(self, section_name: str) -> float:
        """
        Get weight for a specific section.

        Args:
            section_name: One of: basic_info, skills, experience,
                         education, self_evaluation

        Returns:
            float: Weight for that section

        Raises:
            KeyError: If section_name is invalid

        Example:
            >>> weights = WeightSchema()
            >>> weights.get_section_weight("skills")
            2.0
            >>> weights.get_section_weight("invalid")
            # Raises: KeyError
        """
        weights = self.to_dict()

        if section_name not in weights:
            raise KeyError(
                f"Invalid section '{section_name}'. "
                f"Valid sections: {list(weights.keys())}"
            )

        return weights[section_name]

    def __str__(self) -> str:
        """
        String representation for logging/debugging.

        Returns:
            str: Human-readable weight distribution

        Example:
            >>> weights = WeightSchema()
            >>> print(weights)
            Weights(basic_info=1.0, skills=2.0, experience=4.0,
                    education=2.0, self_evaluation=1.0) [Total: 10.0]
        """
        total = sum(self.to_dict().values())
        return (
            f"Weights("
            f"basic_info={self.basic_info}, "
            f"skills={self.skills}, "
            f"experience={self.experience}, "
            f"education={self.education}, "
            f"self_evaluation={self.self_evaluation}"
            f") [Total: {total:.1f}]"
        )

    def __repr__(self) -> str:
        """Representation for debugging."""
        return self.__str__()