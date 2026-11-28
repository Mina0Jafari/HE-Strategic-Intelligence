
"""
Automated tests for the intelligent Query Planner.

Run:
    python -m unittest discover -s tests -p "test_query_planner.py" -v

All OpenAI responses are mocked.
No live API calls are required.
"""

import json
import unittest

from types import SimpleNamespace
from unittest.mock import patch

from ingestion import query_planner as planner


class QueryPlannerTests(unittest.TestCase):

    def setUp(self):
        """Create controlled planning inputs and provider records."""

        self.question = (
            "Compare continuation rates at University of "
            "East London and Anglia Ruskin University "
            "for 2019-2022."
        )

        self.providers = [
            {
                "ukprn": "10007144",
                "provider": "University of East London"
            },
            {
                "ukprn": "10000291",
                "provider": "Anglia Ruskin University"
            }
        ]

        self.routed = {
            "selected_sources": ["ofs_outcomes"],
            "providers": self.providers
        }

        self.valid_plan = {
            "sources": ["ofs_outcomes"],
            "indicator": "Continuation",
            "year": "2019-2022",
            "population": "Taught",
            "mode": "Full-time",
            "level": "FirstDegree",
            "comparison": True
        }

    def run_planner(
        self,
        proposed=None,
        question=None,
        raw_response=None,
        api_error=None,
        api_key="test-api-key",
        routed=None,
        providers=None
    ):
        """Execute the planner using a mocked OpenAI response."""

        if proposed is None:
            proposed = self.valid_plan.copy()

        if question is None:
            question = self.question

        if routed is None:
            routed = self.routed

        if providers is None:
            providers = self.providers

        content = (
            raw_response
            if raw_response is not None
            else json.dumps(proposed)
        )

        response = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=content
                    )
                )
            ],
            usage=SimpleNamespace(
                prompt_tokens=300,
                completion_tokens=60
            )
        )

        with (
            patch.object(
                planner,
                "route_question",
                return_value=routed
            ),
            patch.object(
                planner,
                "providers_in_question",
                return_value=providers
            ),
            patch.object(
                planner.os,
                "getenv",
                return_value=api_key
            ),
            patch.object(
                planner,
                "OpenAI"
            ) as mock_openai
        ):

            create = (
                mock_openai.return_value
                .chat.completions.create
            )

            if api_error is not None:
                create.side_effect = api_error
            else:
                create.return_value = response

            result = planner.plan_question(question)

            if not api_key:
                mock_openai.assert_not_called()
            else:
                create.assert_called_once()

            return result

    def test_valid_statistical_category(self):
        """Verify supported statistical values are accepted."""

        self.assertEqual(
            planner.validate_choice(
                "Continuation",
                planner.ALLOWED_INDICATORS
            ),
            "Continuation"
        )

    def test_case_insensitive_validation(self):
        """Verify category capitalisation and spacing."""

        self.assertEqual(
            planner.validate_choice(
                " full-time ",
                planner.ALLOWED_MODES
            ),
            "Full-time"
        )

    def test_unsupported_category(self):
        """Verify invalid categories return None."""

        for value in [
            "Invalid indicator",
            "",
            None,
            123,
            []
        ]:

            with self.subTest(value=value):

                self.assertIsNone(
                    planner.validate_choice(
                        value,
                        planner.ALLOWED_INDICATORS
                    )
                )

    def test_empty_question(self):
        """Verify empty and invalid questions are rejected."""

        for question in ["", " ", None, 123]:

            with self.subTest(question=question):

                with self.assertRaisesRegex(
                    ValueError,
                    "A strategic question is required"
                ):
                    planner.plan_question(question)

    def test_valid_llm_plan(self):
        """Verify a valid structured plan is returned."""

        result = self.run_planner()

        self.assertEqual(
            result["planning_method"],
            "validated_llm_plan"
        )

        self.assertEqual(
            result["sources"],
            ["ofs_outcomes"]
        )

        self.assertEqual(
            result["indicator"],
            "Continuation"
        )

        self.assertEqual(
            result["population"],
            "Taught"
        )

        self.assertEqual(
            result["mode"],
            "Full-time"
        )

        self.assertEqual(
            result["level"],
            "FirstDegree"
        )

        self.assertIsNone(
            result["planning_error"]
        )

    def test_invalid_source_identifiers(self):
        """Verify unknown sources are excluded."""

        proposed = self.valid_plan.copy()

        proposed["sources"] = [
            "ofs_outcomes",
            "invented_source",
            "unknown_database",
            123
        ]

        result = self.run_planner(proposed)

        self.assertEqual(
            result["sources"],
            ["ofs_outcomes"]
        )

    def test_deterministic_source_preservation(self):
        """Verify deterministic source matches are retained."""

        proposed = self.valid_plan.copy()

        proposed["sources"] = ["institutional"]

        result = self.run_planner(proposed)

        self.assertEqual(
            set(result["sources"]),
            {"institutional", "ofs_outcomes"}
        )

    def test_invalid_source_format(self):
        """Verify malformed source structures are handled."""

        for value in [
            "ofs_outcomes",
            None,
            123,
            {"source": "ofs_outcomes"}
        ]:

            with self.subTest(value=value):

                proposed = self.valid_plan.copy()
                proposed["sources"] = value

                result = self.run_planner(proposed)

                self.assertEqual(
                    result["sources"],
                    ["ofs_outcomes"]
                )

    def test_verified_provider_selection(self):
        """Verify invented provider IDs are ignored."""

        proposed = self.valid_plan.copy()

        proposed["providers"] = [
            {
                "ukprn": "99999999",
                "provider": "Invented University"
            }
        ]

        result = self.run_planner(proposed)

        self.assertEqual(
            result["providers"],
            self.providers
        )

        self.assertNotIn(
            "99999999",
            str(result["providers"])
        )

    def test_explicit_reporting_year(self):
        """Verify explicitly requested reporting years."""

        result = self.run_planner()

        self.assertEqual(
            result["year"],
            "2019-2022"
        )

    def test_invented_reporting_year(self):
        """Verify unrequested reporting years are rejected."""

        proposed = self.valid_plan.copy()
        proposed["year"] = "2024/25"

        result = self.run_planner(proposed)

        self.assertIsNone(
            result["year"]
        )

    def test_invalid_statistical_dimensions(self):
        """Verify unsupported dimensions are removed."""

        proposed = self.valid_plan.copy()

        proposed.update({
            "indicator": "Invented indicator",
            "population": "Unknown population",
            "mode": "Unknown mode",
            "level": "Unknown qualification"
        })

        result = self.run_planner(proposed)

        for field in [
            "indicator",
            "population",
            "mode",
            "level"
        ]:

            self.assertIsNone(
                result[field]
            )

    def test_missing_statistical_dimensions(self):
        """Verify unspecified dimensions remain None."""

        proposed = {
            "sources": ["ofs_outcomes"]
        }

        result = self.run_planner(proposed)

        for field in [
            "indicator",
            "year",
            "population",
            "mode",
            "level"
        ]:

            self.assertIsNone(
                result[field]
            )

    def test_multiple_provider_comparison(self):
        """Verify multiple providers activate comparison."""

        proposed = self.valid_plan.copy()
        proposed["comparison"] = False

        result = self.run_planner(proposed)

        self.assertTrue(
            result["comparison"]
        )

    def test_missing_api_credentials(self):
        """Verify fallback when API credentials are absent."""

        result = self.run_planner(
            api_key=""
        )

        self.assertEqual(
            result["planning_method"],
            "deterministic_fallback"
        )

        self.assertEqual(
            result["sources"],
            ["ofs_outcomes"]
        )

        self.assertIn(
            "OPENAI_API_KEY",
            result["planning_error"]
        )

    def test_api_execution_failure(self):
        """Verify controlled fallback after an API error."""

        result = self.run_planner(
            api_error=RuntimeError(
                "Simulated API failure"
            )
        )

        self.assertEqual(
            result["planning_method"],
            "deterministic_fallback"
        )

        self.assertIn(
            "Simulated API failure",
            result["planning_error"]
        )

        self.assertEqual(
            result["providers"],
            self.providers
        )

    def test_invalid_json_response(self):
        """Verify fallback for malformed JSON."""

        result = self.run_planner(
            raw_response="This is not valid JSON"
        )

        self.assertEqual(
            result["planning_method"],
            "deterministic_fallback"
        )

        self.assertIn(
            "JSONDecodeError",
            result["planning_error"]
        )

    def test_invalid_response_structure(self):
        """Verify non-object JSON responses are rejected."""

        result = self.run_planner(
            raw_response='["ofs_outcomes"]'
        )

        self.assertEqual(
            result["planning_method"],
            "deterministic_fallback"
        )

        self.assertIn(
            "Planner did not return an object",
            result["planning_error"]
        )

    def test_token_usage_recording(self):
        """Verify planning token consumption is recorded."""

        result = self.run_planner()

        self.assertEqual(
            result["usage"]["input_tokens"],
            300
        )

        self.assertEqual(
            result["usage"]["output_tokens"],
            60
        )

    def test_default_source_selection(self):
        """Verify the default source when no valid matches exist."""

        result = self.run_planner(
            proposed={
                "sources": ["invalid_source"]
            },
            routed={
                "selected_sources": [],
                "providers": []
            },
            providers=[]
        )

        self.assertEqual(
            result["sources"],
            ["institutional"]
        )

        self.assertEqual(
            result["providers"],
            []
        )


if __name__ == "__main__":
    unittest.main()
