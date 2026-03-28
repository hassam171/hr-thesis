"""
Unit tests for WeightSchema - FULLY CORRECTED VERSION

All weights now properly sum to 10.0

Author: Hassam Kafeel
"""

import pytest
from src.schemas.weight_schema import WeightSchema


class TestWeightSchemaDefaults:
    """Test default weight values."""

    def test_default_weights_sum_to_ten(self):
        """Default weights should sum to exactly 10.0"""
        weights = WeightSchema()
        total = sum(weights.to_dict().values())
        assert abs(total - 10.0) < 0.01, f"Expected 10.0, got {total}"

    def test_default_individual_values(self):
        """Test each default weight value matches thesis specification"""
        weights = WeightSchema()

        assert weights.basic_info == 1.0
        assert weights.skills == 2.0
        assert weights.experience == 4.0
        assert weights.education == 2.0
        assert weights.self_evaluation == 1.0


class TestWeightSchemaRanges:
    """Test that weight ranges are enforced."""

    def test_basic_info_minimum_boundary(self):
        """basic_info minimum is 0.5"""
        weights = WeightSchema(
            basic_info=0.5,
            skills=2.0,
            experience=4.5,
            education=2.5,
            self_evaluation=0.5
        )
        # 0.5 + 2.0 + 4.5 + 2.5 + 0.5 = 10.0 ✅
        assert weights.basic_info == 0.5

    def test_basic_info_maximum_boundary(self):
        """basic_info maximum is 1.5"""
        weights = WeightSchema(
            basic_info=1.5,
            skills=2.0,
            experience=4.0,
            education=2.0,  # ← FIXED: 1.5 to 2.0
            self_evaluation=0.5
        )
        # 1.5 + 2.0 + 4.0 + 2.0 + 0.5 = 10.0 ✅
        assert weights.basic_info == 1.5

    def test_basic_info_below_minimum_fails(self):
        """basic_info below 0.5 should raise validation error"""
        with pytest.raises(Exception):
            WeightSchema(
                basic_info=0.4,
                skills=2.0,
                experience=4.5,
                education=2.5,
                self_evaluation=0.6
            )

    def test_basic_info_above_maximum_fails(self):
        """basic_info above 1.5 should raise validation error"""
        with pytest.raises(Exception):
            WeightSchema(
                basic_info=1.6,
                skills=2.0,
                experience=4.0,
                education=1.5,
                self_evaluation=0.9
            )

    def test_skills_range(self):
        """Skills range is 2.0-4.0"""
        # Minimum
        weights_min = WeightSchema(
            basic_info=1.0,
            skills=2.0,
            experience=4.5,
            education=2.0,
            self_evaluation=0.5
        )
        # 1.0 + 2.0 + 4.5 + 2.0 + 0.5 = 10.0 ✅
        assert weights_min.skills == 2.0

        # Maximum
        weights_max = WeightSchema(
            basic_info=0.5,
            skills=4.0,
            experience=4.0,
            education=1.0,
            self_evaluation=0.5
        )
        # 0.5 + 4.0 + 4.0 + 1.0 + 0.5 = 10.0 ✅
        assert weights_max.skills == 4.0

    def test_experience_range(self):
        """Experience range is 2.0-5.0"""
        # Minimum
        weights_min = WeightSchema(
            basic_info=1.0,
            skills=2.5,
            experience=2.0,
            education=3.0,
            self_evaluation=1.5
        )
        # 1.0 + 2.5 + 2.0 + 3.0 + 1.5 = 10.0 ✅
        assert weights_min.experience == 2.0

        # Maximum
        weights_max = WeightSchema(
            basic_info=0.5,
            skills=2.0,
            experience=5.0,
            education=2.0,
            self_evaluation=0.5
        )
        # 0.5 + 2.0 + 5.0 + 2.0 + 0.5 = 10.0 ✅
        assert weights_max.experience == 5.0

    def test_education_range(self):
        """Education range is 1.0-3.0"""
        # Minimum
        weights_min = WeightSchema(
            basic_info=0.5,
            skills=4.0,
            experience=4.0,
            education=1.0,
            self_evaluation=0.5
        )
        # 0.5 + 4.0 + 4.0 + 1.0 + 0.5 = 10.0 ✅
        assert weights_min.education == 1.0

        # Maximum
        weights_max = WeightSchema(
            basic_info=1.0,
            skills=2.5,
            experience=2.0,
            education=3.0,
            self_evaluation=1.5
        )
        # 1.0 + 2.5 + 2.0 + 3.0 + 1.5 = 10.0 ✅
        assert weights_max.education == 3.0

    def test_self_evaluation_range(self):
        """Self-evaluation range is 0.5-1.5"""
        # Minimum
        weights_min = WeightSchema(
            basic_info=0.5,
            skills=4.0,
            experience=4.0,
            education=1.0,
            self_evaluation=0.5
        )
        # 0.5 + 4.0 + 4.0 + 1.0 + 0.5 = 10.0 ✅
        assert weights_min.self_evaluation == 0.5

        # Maximum
        weights_max = WeightSchema(
            basic_info=1.0,
            skills=2.5,
            experience=2.0,
            education=3.0,
            self_evaluation=1.5
        )
        # 1.0 + 2.5 + 2.0 + 3.0 + 1.5 = 10.0 ✅
        assert weights_max.self_evaluation == 1.5


class TestWeightSchemaTotalValidation:
    """Test that weights must sum to 10.0"""

    def test_weights_sum_to_ten_valid(self):
        """Valid weights that sum to 10.0 should pass"""
        weights = WeightSchema(
            basic_info=1.0,
            skills=3.5,
            experience=3.5,
            education=1.5,
            self_evaluation=0.5
        )
        # 1.0 + 3.5 + 3.5 + 1.5 + 0.5 = 10.0 ✅
        total = sum(weights.to_dict().values())
        assert abs(total - 10.0) < 0.01

    def test_weights_sum_too_high_fails(self):
        """Weights summing above 10.0 should raise ValueError"""
        with pytest.raises(ValueError, match="must sum to 10.0"):
            WeightSchema(
                basic_info=1.5,
                skills=4.0,
                experience=4.0,
                education=2.0,
                self_evaluation=1.0
                # Total = 12.5 ❌
            )

    def test_weights_sum_too_low_fails(self):
        """Weights summing below 10.0 should raise ValueError"""
        with pytest.raises(ValueError, match="must sum to 10.0"):
            WeightSchema(
                basic_info=0.5,
                skills=2.0,
                experience=2.0,
                education=1.0,
                self_evaluation=0.5
                # Total = 6.0 ❌
            )

    def test_floating_point_tolerance(self):
        """Small floating-point errors (< 0.01) should be allowed"""
        weights = WeightSchema(
            basic_info=1.0,
            skills=2.0,
            experience=4.0,
            education=2.0,
            self_evaluation=1.0
        )
        # 1.0 + 2.0 + 4.0 + 2.0 + 1.0 = 10.0 ✅
        assert weights is not None


class TestWeightSchemaJobRoleScenarios:
    """Test realistic job role weight distributions."""

    def test_senior_technical_role(self):
        """Senior technical role: High skills and experience"""
        weights = WeightSchema(
            basic_info=0.5,
            skills=4.0,
            experience=4.0,
            education=1.0,
            self_evaluation=0.5
        )
        # 0.5 + 4.0 + 4.0 + 1.0 + 0.5 = 10.0 ✅

        assert weights.skills == 4.0
        assert weights.experience >= 4.0
        assert sum(weights.to_dict().values()) == 10.0

    def test_entry_level_role(self):
        """Entry-level role: High education, low experience"""
        weights = WeightSchema(
            basic_info=1.0,
            skills=2.5,
            experience=2.0,
            education=3.0,
            self_evaluation=1.5
        )
        # 1.0 + 2.5 + 2.0 + 3.0 + 1.5 = 10.0 ✅

        assert weights.experience == 2.0
        assert weights.education == 3.0
        assert sum(weights.to_dict().values()) == 10.0

    def test_mid_level_balanced_role(self):
        """Mid-level role: Balanced weights"""
        weights = WeightSchema(
            basic_info=1.0,
            skills=3.0,
            experience=3.5,
            education=2.0,
            self_evaluation=0.5
        )
        # 1.0 + 3.0 + 3.5 + 2.0 + 0.5 = 10.0 ✅

        assert 3.0 <= weights.experience <= 4.0
        assert 2.5 <= weights.skills <= 3.5
        assert sum(weights.to_dict().values()) == 10.0

    def test_remote_role_high_self_eval(self):
        """Remote role: Higher self-evaluation weight"""
        weights = WeightSchema(
            basic_info=1.0,
            skills=3.0,
            experience=3.5,
            education=1.0,
            self_evaluation=1.5
        )
        # 1.0 + 3.0 + 3.5 + 1.0 + 1.5 = 10.0 ✅

        assert weights.self_evaluation == 1.5
        assert sum(weights.to_dict().values()) == 10.0

    def test_phd_required_role(self):
        """Research role requiring PhD: High education weight"""
        weights = WeightSchema(
            basic_info=0.5,
            skills=2.5,
            experience=3.0,
            education=3.0,
            self_evaluation=1.0
        )
        # 0.5 + 2.5 + 3.0 + 3.0 + 1.0 = 10.0 ✅

        assert weights.education == 3.0
        assert sum(weights.to_dict().values()) == 10.0


class TestWeightSchemaHelperMethods:
    """Test helper methods like to_dict() and get_section_weight()"""

    def test_to_dict_returns_correct_structure(self):
        """to_dict() should return all 5 sections"""
        weights = WeightSchema()
        weights_dict = weights.to_dict()

        assert isinstance(weights_dict, dict)
        assert len(weights_dict) == 5
        assert "basic_info" in weights_dict
        assert "skills" in weights_dict
        assert "experience" in weights_dict
        assert "education" in weights_dict
        assert "self_evaluation" in weights_dict

    def test_to_dict_values_match(self):
        """to_dict() values should match object attributes"""
        weights = WeightSchema(
            basic_info=1.5,
            skills=3.5,
            experience=3.0,
            education=1.5,
            self_evaluation=0.5
        )
        # 1.5 + 3.5 + 3.0 + 1.5 + 0.5 = 10.0 ✅
        weights_dict = weights.to_dict()

        assert weights_dict["basic_info"] == 1.5
        assert weights_dict["skills"] == 3.5
        assert weights_dict["experience"] == 3.0
        assert weights_dict["education"] == 1.5
        assert weights_dict["self_evaluation"] == 0.5

    def test_get_section_weight_valid(self):
        """get_section_weight() should return correct weight"""
        weights = WeightSchema()

        assert weights.get_section_weight("basic_info") == 1.0
        assert weights.get_section_weight("skills") == 2.0
        assert weights.get_section_weight("experience") == 4.0
        assert weights.get_section_weight("education") == 2.0
        assert weights.get_section_weight("self_evaluation") == 1.0

    def test_get_section_weight_invalid_raises_error(self):
        """get_section_weight() with invalid section should raise KeyError"""
        weights = WeightSchema()

        with pytest.raises(KeyError, match="Invalid section"):
            weights.get_section_weight("invalid_section")

        with pytest.raises(KeyError):
            weights.get_section_weight("certifications")

    def test_string_representation(self):
        """__str__() should return readable format"""
        weights = WeightSchema()
        string_repr = str(weights)

        assert "Weights(" in string_repr
        assert "basic_info=1.0" in string_repr
        assert "Total: 10.0" in string_repr

    def test_repr_same_as_str(self):
        """__repr__() should match __str__()"""
        weights = WeightSchema()

        assert str(weights) == repr(weights)


class TestWeightSchemaEdgeCases:
    """Test edge cases and boundary conditions."""

    def test_minimum_constraints(self):
        """Test that sum constraint affects minimum values"""
        # All mins: 0.5 + 2.0 + 2.0 + 1.0 + 0.5 = 6.0
        # Need 4.0 more, distribute to stay in ranges
        weights = WeightSchema(
            basic_info=0.5,
            skills=2.0,
            experience=4.0,  # Add extra here
            education=2.0,
            self_evaluation=1.5
        )
        # 0.5 + 2.0 + 4.0 + 2.0 + 1.5 = 10.0 ✅

        total = sum(weights.to_dict().values())
        assert abs(total - 10.0) < 0.01

    def test_extreme_technical_role(self):
        """Extreme technical role: Max skills, high experience, min education"""
        weights = WeightSchema(
            basic_info=0.5,
            skills=4.0,
            experience=4.0,
            education=1.0,
            self_evaluation=0.5
        )
        # 0.5 + 4.0 + 4.0 + 1.0 + 0.5 = 10.0 ✅

        assert weights.skills == 4.0
        assert weights.education == 1.0
        assert sum(weights.to_dict().values()) == 10.0

    def test_floating_point_precision(self):
        """Test with decimal values that might cause floating-point issues"""
        weights = WeightSchema(
            basic_info=0.7,
            skills=3.3,
            experience=3.7,
            education=1.8,
            self_evaluation=0.5
        )
        # 0.7 + 3.3 + 3.7 + 1.8 + 0.5 = 10.0 ✅

        total = sum(weights.to_dict().values())
        assert abs(total - 10.0) < 0.01


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))