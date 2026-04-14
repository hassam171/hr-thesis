"""
Tests for resume schema models.

This file contains unit tests for individual schema components
(BasicInfo, Education, Experience) and integration tests for the
complete ResumeSchema. These tests validate schema correctness
independently of any LLM or extraction logic.
"""

from src.schemas.resume_schema import Education, Experience, BasicInfo, ResumeSchema

# -------------------------------------------------------------------
# BasicInfo Tests (Unit Tests)
# -------------------------------------------------------------------

def test_basic_info_full_data():
    """
    Test BasicInfo with all fields provided.
    Ensures optional fields are correctly populated.
    """
    data = {
        "name": "Ali Khan",
        "email": "ali@email.com",
        "phone": "0300-1234567",
        "linkedin": "https://linkedin.com/in/ali",
        "github": "https://github.com/ali",
        "portfolio": "https://ali.dev",
    }

    info = BasicInfo(**data)

    assert info.name == "Ali Khan"
    assert info.email == "ali@email.com"
    assert info.phone == "0300-1234567"
    assert info.linkedin == "https://linkedin.com/in/ali"
    assert info.github == "https://github.com/ali"
    assert info.portfolio == "https://ali.dev"


def test_basic_info_missing_fields():
    """
    Test BasicInfo when only minimal data is provided.
    Verifies that unspecified fields default to None.
    """
    data = {"name": "Ali Khan"}

    info = BasicInfo(**data)

    assert info.name == "Ali Khan"
    assert info.email is None
    assert info.phone is None
    assert info.linkedin is None
    assert info.github is None
    assert info.portfolio is None


# -------------------------------------------------------------------
# Education Tests (Unit Tests)
# -------------------------------------------------------------------

def test_education_full_data():
    """
    Test Education with all fields present.
    """
    data = {
        "degree": "BS Computer Science",
        "university": "FAST NUCES",
        "year": "2019–2023",
    }

    edu = Education(**data)

    assert edu.degree == "BS Computer Science"
    assert edu.university == "FAST NUCES"
    assert edu.year == "2019–2023"


def test_education_missing_fields():
    """
    Test Education with missing optional fields.
    """
    data = {"degree": "BS Computer Science"}

    edu = Education(**data)

    assert edu.degree == "BS Computer Science"
    assert edu.university is None
    assert edu.year is None


# -------------------------------------------------------------------
# Experience Tests (Unit Tests)
# -------------------------------------------------------------------

def test_experience_full_data():
    """
    Test Experience with detailed, bullet-style description.
    """
    data = {
        "role": "Software Engineer",
        "organization": "ABC Corp",
        "duration": "Jan 2021 – Present",
        "description": (
            "• Built REST APIs in Python\n"
            "• Improved system latency by 30%\n"
            "• Mentored junior engineers"
        ),
    }

    exp = Experience(**data)

    assert exp.role == "Software Engineer"
    assert exp.organization == "ABC Corp"
    assert exp.duration == "Jan 2021 – Present"
    assert "Built REST APIs" in exp.description
    assert "Mentored junior engineers" in exp.description


def test_experience_missing_fields():
    """
    Test Experience with only role provided.
    """
    data = {"role": "Research Assistant"}

    exp = Experience(**data)

    assert exp.role == "Research Assistant"
    assert exp.organization is None
    assert exp.duration is None
    assert exp.description is None


# -------------------------------------------------------------------
# ResumeSchema Tests (Integration Tests)
# -------------------------------------------------------------------

def test_resume_schema_full():
    """
    Integration test for ResumeSchema with all sections populated.
    Ensures nested schemas work correctly together.
    """
    data = {
        "basic_info": {
            "name": "Ali Khan",
            "email": "ali@email.com",
            "phone": "0300-1234567",
            "linkedin": "https://linkedin.com/in/ali",
        },
        "skills": [
            "Python",
            "SQL",
            "AWS Certified Solutions Architect",
        ],
        "education": [
            {
                "degree": "BS Computer Science",
                "university": "FAST NUCES",
                "year": "2019–2023",
            }
        ],
        "experience": [
            {
                "role": "Software Engineer",
                "organization": "ABC Corp",
                "duration": "Jan 2021 – Present",
                "description": "Built backend APIs in Python",
            }
        ],
        "self_evaluation": (
            "Motivated AI engineer with interest in backend systems"
        ),
    }

    resume = ResumeSchema(**data)

    assert resume.basic_info.name == "Ali Khan"
    assert resume.basic_info.email == "ali@email.com"
    assert "Python" in resume.skills
    assert len(resume.education) == 1
    assert len(resume.experience) == 1
    assert resume.self_evaluation is not None


def test_resume_schema_minimal():
    """
    Integration test for ResumeSchema with no input data.
    Verifies defaults and optional fields behave correctly.
    """
    resume = ResumeSchema()

    assert resume.basic_info is None
    assert resume.skills == []
    assert resume.education == []
    assert resume.experience == []
    assert resume.self_evaluation is None
