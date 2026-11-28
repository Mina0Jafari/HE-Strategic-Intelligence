
"""
Automated tests for provider identification and UKPRN resolution.

Run:
    python -m unittest discover -s tests -p "test_provider_resolver.py" -v
"""

import unittest

from unittest.mock import patch

from ingestion import provider_resolver as resolver


class ProviderResolverTests(unittest.TestCase):

    def setUp(self):
        """Create a controlled provider catalogue."""

        self.records = [
            {
                "ukprn": "10007144",
                "provider": "University of East London"
            },
            {
                "ukprn": "10000291",
                "provider": "Anglia Ruskin University"
            },
            {
                "ukprn": "10007773",
                "provider": "The University of Oxford"
            }
        ]

        self.uel = {
            "provider": "University of East London",
            "ukprn": "10007144"
        }

        self.aru = {
            "provider": "Anglia Ruskin University",
            "ukprn": "10000291"
        }

        self.oxford = {
            "provider": "The University of Oxford",
            "ukprn": "10007773"
        }

    def resolve(self, identifier, records=None):
        """Resolve a provider using controlled catalogue data."""

        if records is None:
            records = self.records

        with patch.object(
            resolver,
            "list_hesa_providers",
            return_value=records
        ):
            return resolver.resolve_provider(
                identifier
            )

    def identify(self, question, records=None):
        """Identify providers within a controlled question."""

        if records is None:
            records = self.records

        with patch.object(
            resolver,
            "list_hesa_providers",
            return_value=records
        ):
            return resolver.providers_in_question(
                question
            )

    def test_name_capitalisation(self):
        """Verify case-insensitive name normalisation."""

        result = resolver.normalise_name(
            "UNIVERSITY OF EAST LONDON"
        )

        self.assertEqual(
            result,
            "university of east london"
        )

    def test_whitespace_normalisation(self):
        """Verify redundant whitespace is removed."""

        result = resolver.normalise_name(
            "  University   of   East London  "
        )

        self.assertEqual(
            result,
            "university of east london"
        )

    def test_punctuation_normalisation(self):
        """Verify punctuation is replaced appropriately."""

        result = resolver.normalise_name(
            "Anglia-Ruskin University!"
        )

        self.assertEqual(
            result,
            "anglia ruskin university"
        )

    def test_leading_article_removal(self):
        """Verify leading articles are removed."""

        result = resolver.normalise_name(
            "The University of Oxford"
        )

        self.assertEqual(
            result,
            "university of oxford"
        )

    def test_catalogue_construction(self):
        """Verify catalogue fields and normalised names."""

        with patch.object(
            resolver,
            "list_hesa_providers",
            return_value=self.records
        ):
            catalogue = resolver.get_provider_catalogue()

        self.assertEqual(
            len(catalogue),
            3
        )

        self.assertEqual(
            catalogue[0],
            {
                "ukprn": "10007144",
                "name": "University of East London",
                "normalised_name": (
                    "university of east london"
                )
            }
        )

        self.assertEqual(
            catalogue[2]["normalised_name"],
            "university of oxford"
        )

    def test_provider_resolution_by_name(self):
        """Verify provider resolution by normalised name."""

        for name in [
            "University of East London",
            "UNIVERSITY OF EAST LONDON",
            "  university of east london  ",
            "The University of East London"
        ]:

            with self.subTest(name=name):

                result = self.resolve(name)

                self.assertEqual(
                    result,
                    self.uel
                )

        self.assertEqual(
            self.resolve("University of Oxford"),
            self.oxford
        )

    def test_provider_resolution_by_ukprn(self):
        """Verify exact UKPRN-based resolution."""

        self.assertEqual(
            self.resolve("10007144"),
            self.uel
        )

        self.assertEqual(
            self.resolve("10000291"),
            self.aru
        )

    def test_unknown_provider(self):
        """Verify unknown providers are rejected."""

        with self.assertRaisesRegex(
            ValueError,
            "Unable to uniquely resolve provider"
        ):
            self.resolve(
                "Example Invalid University"
            )

    def test_partial_provider_name(self):
        """Verify incomplete provider names are not guessed."""

        for name in [
            "East London",
            "Anglia Ruskin",
            "Oxford"
        ]:

            with self.subTest(name=name):

                with self.assertRaisesRegex(
                    ValueError,
                    "Unable to uniquely resolve provider"
                ):
                    self.resolve(name)

    def test_ambiguous_provider_name(self):
        """Verify ambiguous direct name resolution is rejected."""

        records = self.records + [
            {
                "ukprn": "99999999",
                "provider": "The University of East London"
            }
        ]

        with self.assertRaisesRegex(
            ValueError,
            "Unable to uniquely resolve provider"
        ):
            self.resolve(
                "University of East London",
                records=records
            )

    def test_single_provider_question(self):
        """Verify identification within natural-language questions."""

        result = self.identify(
            "What are the student enrolments at "
            "Anglia Ruskin University?"
        )

        self.assertEqual(
            result,
            [self.aru]
        )

    def test_multiple_provider_question(self):
        """Verify multiple providers are identified."""

        result = self.identify(
            "Compare continuation rates at "
            "University of East London and "
            "Anglia Ruskin University."
        )

        self.assertEqual(
            len(result),
            2
        )

        self.assertEqual(
            {item["ukprn"] for item in result},
            {"10007144", "10000291"}
        )

    def test_ukprn_within_question(self):
        """Verify explicit UKPRNs in strategic questions."""

        result = self.identify(
            "Show enrolment figures for UKPRN 10007144."
        )

        self.assertEqual(
            result,
            [self.uel]
        )

    def test_duplicate_provider_mentions(self):
        """Verify repeated mentions are deduplicated."""

        result = self.identify(
            "Compare previous University of East London "
            "results with current University of East London "
            "results, UKPRN 10007144."
        )

        self.assertEqual(
            result,
            [self.uel]
        )

    def test_unknown_ukprn(self):
        """Verify unknown UKPRNs are not guessed."""

        result = self.identify(
            "Show results for UKPRN 99999999."
        )

        self.assertEqual(
            result,
            []
        )

    def test_incorrect_number_length(self):
        """Verify numbers outside UKPRN length are ignored."""

        for number in [
            "1000714",
            "100071440",
            "110007144"
        ]:

            with self.subTest(number=number):

                result = self.identify(
                    f"Show results for {number}."
                )

                self.assertEqual(
                    result,
                    []
                )

    def test_provider_word_boundaries(self):
        """Verify partial word matches are prevented."""

        for question in [
            "Show results for XUniversity of East London.",
            "Compare University of East Londonshire.",
            "Show results for Anglia Ruskin UniversityXYZ."
        ]:

            with self.subTest(question=question):

                result = self.identify(question)

                self.assertEqual(
                    result,
                    []
                )

    def test_question_without_providers(self):
        """Verify generic questions do not invent providers."""

        result = self.identify(
            "What are the main strategic challenges "
            "facing higher education institutions?"
        )

        self.assertEqual(
            result,
            []
        )


if __name__ == "__main__":
    unittest.main()
