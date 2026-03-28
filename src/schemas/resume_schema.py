from typing import List, Optional
from pydantic import BaseModel, Field, EmailStr

class BasicInfo(BaseModel):
    """
    Contains basic personal and contact information.

    This section corresponds to the 'Basic Information' category
    defined in the thesis. These fields are extracted for completeness
    but are not directly used in the scoring mechanism.
    """

    name: Optional[str] = Field(
        default=None,
        description="Candidate full name"
    )

    email: Optional[EmailStr] = Field(
        default=None,
        description="Email address"
    )

    phone: Optional[str] = Field(
        default=None,
        description="Phone number as written in the resume"
    )

    linkedin: Optional[str] = Field(
        default=None,
        description="LinkedIn profile URL"
    )

    github: Optional[str] = Field(
        default=None,
        description="GitHub profile URL"
    )

    portfolio: Optional[str] = Field(
        default=None,
        description="Personal website or portfolio URL"
    )

class Education(BaseModel):
    """
    Represents a single educational qualification.

    This model captures formal academic education such as degrees
    obtained from universities or institutions. It is intentionally
    flexible to support different resume formats.
    """

    degree: Optional[str] = Field(
        default=None,
        description="Degree title, e.g. BS Computer Science"
    )

    university: Optional[str] = Field(
        default=None,
        description="Name of the university or institution"
    )

    year: Optional[str] = Field(
        default=None,
        description="Graduation year or duration as written in the resume"
    )

class Experience(BaseModel):
    """
    Represents a single professional or academic experience.

    This includes full-time roles, internships, projects,
    research work, and publications. Detailed responsibilities
    and achievements are captured as free text.
    """

    role: Optional[str] = Field(
        default=None,
        description="Job title, role, or position held"
    )

    organization: Optional[str] = Field(
        default=None,
        description="Company, institution, or organization name"
    )

    duration: Optional[str] = Field(
        default=None,
        description="Employment duration, e.g. 'Jan 2021 – Present'"
    )

    description: Optional[str] = Field(
        default=None,
        description="Work description, projects, or publications"
    )


class ResumeSchema(BaseModel):
    """
    Root schema representing the complete extracted resume.

    This model aggregates all resume sections in alignment with
    the thesis proposal. Only the core sections (education,
    experience, skills, and self-evaluation) are used for scoring,
    while additional metadata is preserved for future extensions.
    """

    # Basic personal and contact information
    basic_info: Optional[BasicInfo] = Field(
        default=None,
        description="Basic personal and contact information"
    )

    # Skills include technical skills, soft skills, certifications, and licenses
    skills: List[str] = Field(
        default_factory=list,
        description=(
            "Technical skills, soft skills, certifications, "
            "and licenses listed in the resume"
        )
    )

    # Academic background
    education: List[Education] = Field(
        default_factory=list,
        description="Educational background"
    )

    # Professional experience, projects, and research work
    experience: List[Experience] = Field(
        default_factory=list,
        description="Professional experience, projects, and research"
    )

    # Free-text self description including interests
    self_evaluation: Optional[str] = Field(
        default=None,
        description=(
            "Free-text self description including summary, objective, "
            "career goals, and interests"
        )
    )
