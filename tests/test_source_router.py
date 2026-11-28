
"""
Automated tests for deterministic evidence source routing.

Run:
    python -m unittest discover -s tests -p "test_source_router.py" -v
"""

import unittest

from unittest.mock import patch

from ingestion import source_router as router


class SourceRouterTests(unittest.TestCase):

    def setUp(self):
        """Create controlled provider information."""

        self.providers = [
            {
                "provider": "University of East London",
                "ukprn": "10007144"
            }
        ]

    def route(
        self,
        question,
        include_institutional=True,
        providers=None
    ):
        """Execute routing with controlled provider resolution."""

        if providers is None:
            providers = []

        with patch.object(
            router,
            "providers_in_question",
            return_value=providers
        ):
            return router.route_question(
                question,
                include_institutional=include_institutional
            )

    def test_question_normalisation(self):
        """Verify capitalisation and whitespace handling."""

        result = router.normalise(
            "  STUDENT   Continuation \n Rates  "
        )

        self.assertEqual(
            result,
            "student continuation rates"
        )

    def test_exact_topic_matching(self):
        """Verify complete topic matching."""

        self.assertTrue(
            router.topic_matches(
                "what does the nss show?",
                "nss"
            )
        )

    def test_topic_word_boundaries(self):
        """Verify partial word matches are prevented."""

        for question in [
            "xnss",
            "nssdata",
            "unrelatednssword"
        ]:

            with self.subTest(question=question):

                self.assertFalse(
                    router.topic_matches(
                        question,
                        "nss"
                    )
                )

    def test_multi_word_topic_matching(self):
        """Verify complete multi-word topic phrases."""

        self.assertTrue(
            router.topic_matches(
                "what are the student continuation rates?",
                "student continuation"
            )
        )

        self.assertFalse(
            router.topic_matches(
                "what are the continuation rates?",
                "student continuation"
            )
        )

    def test_invalid_question(self):
        """Verify invalid questions are rejected."""

        for question in ["", " ", None, 123]:

            with self.subTest(question=question):

                with self.assertRaisesRegex(
                    ValueError,
                    "A strategic question is required"
                ):
                    router.route_question(question)

    def test_hesa_routing(self):
        """Verify enrolment-related questions select HESA."""

        result = self.route(
            "Show HESA student enrolment statistics."
        )

        self.assertIn(
            "hesa",
            result["selected_sources"]
        )

    def test_ofs_outcomes_routing(self):
        """Verify continuation-related questions select OfS."""

        result = self.route(
            "What are the student continuation rates?"
        )

        self.assertIn(
            "ofs_outcomes",
            result["selected_sources"]
        )

    def test_nss_routing(self):
        """Verify student experience questions select NSS."""

        result = self.route(
            "What does the NSS show about academic support?"
        )

        self.assertIn(
            "ofs_nss",
            result["selected_sources"]
        )

    def test_government_policy_routing(self):
        """Verify policy questions select GOV.UK."""

        result = self.route(
            "How could government policy and student "
            "finance affect universities?"
        )

        self.assertIn(
            "govuk",
            result["selected_sources"]
        )

    def test_multiple_source_routing(self):
        """Verify relevant source combinations are selected."""

        result = self.route(
            "How do student continuation rates, student "
            "enrolment and government policy affect "
            "student experience?"
        )

        self.assertEqual(
            set(result["selected_sources"]),
            {
                "ofs_outcomes",
                "ofs_nss",
                "hesa",
                "govuk",
                "institutional"
            }
        )

    def test_institutional_context_inclusion(self):
        """Verify institutional context is included by default."""

        result = self.route(
            "Show HESA student enrolment statistics."
        )

        self.assertIn(
            "institutional",
            result["selected_sources"]
        )

        self.assertEqual(
            result["matches"]["institutional"],
            ["supporting institutional context"]
        )

    def test_institutional_context_exclusion(self):
        """Verify optional institutional context exclusion."""

        result = self.route(
            "Show HESA student enrolment statistics.",
            include_institutional=False
        )

        self.assertEqual(
            result["selected_sources"],
            ["hesa"]
        )

        self.assertNotIn(
            "institutional",
            result["matches"]
        )

    def test_default_routing(self):
        """Verify fallback when no official topics match."""

        result = self.route(
            "What are the main strategic challenges?",
            include_institutional=False
        )

        self.assertEqual(
            result["selected_sources"],
            ["institutional"]
        )

        self.assertEqual(
            result["matches"]["institutional"],
            ["default retrieval"]
        )

    def test_provider_information_preserved(self):
        """Verify resolved provider records are retained."""

        result = self.route(
            "Show HESA statistics for University "
            "of East London.",
            providers=self.providers
        )

        self.assertEqual(
            result["providers"],
            self.providers
        )

    def test_topic_match_recording(self):
        """Verify matching topics are recorded."""

        result = self.route(
            "What does the NSS show about academic support?"
        )

        self.assertIn(
            "nss",
            result["matches"]["ofs_nss"]
        )

        self.assertIn(
            "academic support",
            result["matches"]["ofs_nss"]
        )

    def test_routing_metadata(self):
        """Verify original question and routing method."""

        question = "Show HESA statistics."

        result = self.route(question)

        self.assertEqual(
            result["question"],
            question
        )

        self.assertEqual(
            result["routing_method"],
            "deterministic_topic_matching"
        )

    def test_duplicate_source_prevention(self):
        """Verify repeated topics do not duplicate sources."""

        result = self.route(
            "Compare NSS student satisfaction, student "
            "experience and NSS academic support."
        )

        sources = result["selected_sources"]

        self.assertEqual(
            sources.count("ofs_nss"),
            1
        )

        self.assertEqual(
            len(sources),
            len(set(sources))
        )


if __name__ == "__main__":
    unittest.main()
