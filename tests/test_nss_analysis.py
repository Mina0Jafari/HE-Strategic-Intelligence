
"""
Automated tests for NSS numerical analysis.

Run:
    python -m unittest discover -s tests -p "test_nss_analysis.py" -v
"""

import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from analysis.nss_analysis import analyse_nss, load_nss_data


class NSSAnalysisTests(unittest.TestCase):

    def setUp(self):
        """Create controlled synthetic NSS test records."""

        self.data = pd.DataFrame({
            "UKPRN": [
                "10007144", "10007144",
                "UK", "UK",
                "10007144", "UK"
            ],
            "Provider name": [
                "University of East London",
                "University of East London",
                "UK aggregate",
                "UK aggregate",
                "University of East London",
                "UK aggregate"
            ],
            "Level of study": [
                "All undergraduates",
                "All undergraduates",
                "All undergraduates",
                "All undergraduates",
                "First degree",
                "First degree"
            ],
            "Question": [
                "Q14", "Q15",
                "Q14", "Q15",
                "Q14", "Q14"
            ],
            "Responses": [
                500, 500, 10000,
                10000, 300, 8000
            ],
            "Suppression reason": [
                "", "", "", "", "", ""
            ],
            "Positivity measure (%)": [
                90.4, 87.9,
                76.8, 89.0,
                85.0, 80.0
            ],
            "Benchmark (%)": [
                85.0, 85.0,
                80.0, 85.0,
                82.0, 82.0
            ],
            "Difference (ppt)": [
                5.4, 2.9,
                -3.2, 4.0,
                3.0, -2.0
            ]
        })

        self.workbook = Path(
            "NSS26_Summary_Taught_Full-time.xlsx"
        )

        self.manifest = {
            "download_url": "https://example.org/nss.xlsx",
            "source_page": "https://example.org/nss",
            "sha256": "a" * 64
        }

    def run_analysis(self, data=None, **kwargs):
        """Run NSS analysis using controlled test data."""

        if data is None:
            data = self.data

        with patch(
            "analysis.nss_analysis.load_nss_data",
            return_value=(
                data.copy(),
                self.workbook,
                self.manifest
            )
        ):
            return analyse_nss(**kwargs)

    def test_percentage_point_calculation(self):
        """Verify UEL minus UK aggregate calculations."""

        result = self.run_analysis()["data"]

        q14 = result.loc[
            result["Question"] == "Q14"
        ].iloc[0]

        q15 = result.loc[
            result["Question"] == "Q15"
        ].iloc[0]

        self.assertAlmostEqual(
            q14["Difference (pp)"], 13.6
        )

        self.assertAlmostEqual(
            q15["Difference (pp)"], -1.1
        )

    def test_result_ordering(self):
        """Verify ascending ordering of differences."""

        result = self.run_analysis()["data"]

        self.assertEqual(
            result.iloc[0]["Question"], "Q15"
        )

        self.assertEqual(
            result.iloc[-1]["Question"], "Q14"
        )

        self.assertTrue(
            result["Difference (pp)"].is_monotonic_increasing
        )

    def test_study_level_filtering(self):
        """Verify only the selected study level is used."""

        result = self.run_analysis(
            level="First degree"
        )

        self.assertEqual(
            result["questions_compared"], 1
        )

        self.assertAlmostEqual(
            result["data"].iloc[0]["Difference (pp)"],
            5.0
        )

    def test_question_filtering(self):
        """Verify case-insensitive question filtering."""

        result = self.run_analysis(
            question_filter="q14"
        )

        self.assertEqual(
            result["questions_compared"], 1
        )

        self.assertEqual(
            result["data"].iloc[0]["Question"], "Q14"
        )

    def test_suppressed_results_excluded(self):
        """Verify suppressed results are excluded."""

        data = self.data.copy()

        data.loc[
            0, "Suppression reason"
        ] = "Suppressed"

        result = self.run_analysis(data)

        self.assertEqual(
            result["questions_compared"], 1
        )

        self.assertEqual(
            result["data"].iloc[0]["Question"], "Q15"
        )

    def test_missing_values_excluded(self):
        """Verify missing positivity values are excluded."""

        data = self.data.copy()

        data.loc[
            0, "Positivity measure (%)"
        ] = float("nan")

        result = self.run_analysis(data)

        self.assertEqual(
            result["questions_compared"], 1
        )

        self.assertEqual(
            result["data"].iloc[0]["Question"], "Q15"
        )

    def test_unsupported_study_level(self):
        """Verify unavailable study levels are rejected."""

        with self.assertRaisesRegex(
            ValueError,
            "No NSS records for level"
        ):
            self.run_analysis(level="Invalid level")

    def test_unavailable_comparison_provider(self):
        """Verify absent comparison providers are rejected."""

        with self.assertRaisesRegex(
            ValueError,
            "No matching comparison provider found"
        ):
            self.run_analysis(
                comparison_provider="Example Invalid University"
            )

    def test_missing_uk_aggregate(self):
        """Verify missing UK aggregate records are rejected."""

        data = self.data[
            self.data["UKPRN"] != "UK"
        ].copy()

        with self.assertRaisesRegex(
            ValueError,
            "No published UK aggregate records found"
        ):
            self.run_analysis(data)

    def test_duplicate_uel_records(self):
        """Verify duplicate UEL questions are rejected."""

        data = pd.concat(
            [self.data, self.data.iloc[[0]]],
            ignore_index=True
        )

        with self.assertRaisesRegex(
            ValueError,
            "Duplicate UEL question records found"
        ):
            self.run_analysis(data)

    def test_duplicate_comparator_records(self):
        """Verify duplicate comparator questions are rejected."""

        data = pd.concat(
            [self.data, self.data.iloc[[2]]],
            ignore_index=True
        )

        with self.assertRaisesRegex(
            ValueError,
            "Duplicate comparison question records found"
        ):
            self.run_analysis(data)

    def test_no_common_questions(self):
        """Verify comparisons require matching questions."""

        data = self.data.copy()

        data.loc[2, "Question"] = "Q99"
        data.loc[3, "Question"] = "Q100"

        with self.assertRaisesRegex(
            ValueError,
            "no common published questions"
        ):
            self.run_analysis(data)

    def test_source_provenance(self):
        """Verify source provenance is retained."""

        result = self.run_analysis()

        self.assertEqual(
            result["publisher"], "Office for Students"
        )

        self.assertEqual(
            result["source_type"], "official_public_data"
        )

        self.assertEqual(
            result["comparison_label"], "UK aggregate"
        )

        self.assertEqual(
            result["study_mode"], "Full-time"
        )

        self.assertEqual(
            result["workbook"], self.workbook.name
        )

        self.assertEqual(
            result["source_url"],
            self.manifest["download_url"]
        )

        self.assertEqual(
            result["source_page"],
            self.manifest["source_page"]
        )

        self.assertEqual(
            result["sha256"],
            self.manifest["sha256"]
        )

    def test_missing_required_columns(self):
        """Verify missing workbook columns are rejected."""

        data = self.data.drop(
            columns=["Positivity measure (%)"]
        )

        with (
            patch(
                "analysis.nss_analysis.find_latest_workbook",
                return_value=self.workbook
            ),
            patch(
                "analysis.nss_analysis.pd.read_excel",
                return_value=data
            )
        ):
            with self.assertRaisesRegex(
                ValueError,
                "Missing NSS columns"
            ):
                load_nss_data()

    def test_invalid_positivity_percentages(self):
        """Verify positivity values outside 0–100 are rejected."""

        for invalid_value in [-1, 101]:

            with self.subTest(value=invalid_value):

                data = self.data.copy()

                data.loc[
                    0, "Positivity measure (%)"
                ] = invalid_value

                with (
                    patch(
                        "analysis.nss_analysis.find_latest_workbook",
                        return_value=self.workbook
                    ),
                    patch(
                        "analysis.nss_analysis.pd.read_excel",
                        return_value=data
                    )
                ):
                    with self.assertRaisesRegex(
                        ValueError,
                        "positivity values outside"
                    ):
                        load_nss_data()


if __name__ == "__main__":
    unittest.main()
