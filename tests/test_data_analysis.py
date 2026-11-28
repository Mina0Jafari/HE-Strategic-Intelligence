
"""
Automated tests for institutional retention analysis.

Run:
    python -m unittest discover -s tests -p "test_data_analysis.py" -v
"""

import unittest
from unittest.mock import patch

import pandas as pd

from analysis.data_analysis import analyse_retention


class RetentionAnalysisTests(unittest.TestCase):

    def setUp(self):
        """Create controlled synthetic retention records."""

        self.data = pd.DataFrame({
            "Academic Year": [
                "2021/22", "2024/25",
                "2021/22", "2024/25",
                "2021/22", "2024/25"
            ],
            "School": [
                "ACE", "ACE",
                "Business", "Business",
                "ACE", "ACE"
            ],
            "Level": [
                "Undergraduate", "Undergraduate",
                "Undergraduate", "Undergraduate",
                "Postgraduate", "Postgraduate"
            ],
            "Retention Rate": [
                91, 84,
                88, 86,
                95, 97
            ],
            "Target": [
                90, 90,
                90, 90,
                90, 90
            ]
        })

    def run_analysis(self, data=None, **kwargs):
        """Run analysis using controlled workbook data."""

        if data is None:
            data = self.data

        with patch(
            "analysis.data_analysis.load_excel_workbook",
            return_value={"Student Retention": data}
        ):
            return analyse_retention(**kwargs)

    def test_retention_change_calculation(self):
        """Verify percentage-point calculations."""

        result = self.run_analysis()

        ace = result.loc[
            result["School"] == "ACE"
        ].iloc[0]

        business = result.loc[
            result["School"] == "Business"
        ].iloc[0]

        self.assertEqual(ace["Change (pp)"], -7)
        self.assertEqual(business["Change (pp)"], -2)

    def test_largest_decline_identification(self):
        """Verify schools are ranked by retention change."""

        result = self.run_analysis()

        self.assertEqual(result.iloc[0]["School"], "ACE")
        self.assertEqual(result.iloc[0]["Change (pp)"], -7)

    def test_single_year_analysis(self):
        """Verify a single year does not produce a change."""

        result = self.run_analysis(
            start_year="2024/25",
            end_year="2024/25"
        )

        self.assertIn("2024/25", result.columns)
        self.assertTrue(result["Change (pp)"].isna().all())

    def test_undergraduate_filtering(self):
        """Verify postgraduate records are excluded."""

        result = self.run_analysis()

        ace = result.loc[
            result["School"] == "ACE"
        ].iloc[0]

        self.assertEqual(len(result), 2)
        self.assertEqual(ace["2021/22"], 91)
        self.assertEqual(ace["2024/25"], 84)

    def test_missing_worksheet(self):
        """Verify missing retention worksheets are rejected."""

        with patch(
            "analysis.data_analysis.load_excel_workbook",
            return_value={}
        ):
            with self.assertRaisesRegex(
                ValueError,
                "Student Retention worksheet not found"
            ):
                analyse_retention()

    def test_missing_required_column(self):
        """Verify incomplete dataset schemas are rejected."""

        invalid_data = self.data.drop(columns=["Target"])

        with self.assertRaisesRegex(
            ValueError,
            "Missing required columns"
        ):
            self.run_analysis(invalid_data)

    def test_invalid_retention_rate(self):
        """Verify retention rates outside 0–100 are rejected."""

        for invalid_rate in [-1, 101]:
            with self.subTest(rate=invalid_rate):

                invalid_data = self.data.copy()

                invalid_data.loc[
                    0, "Retention Rate"
                ] = invalid_rate

                with self.assertRaisesRegex(
                    ValueError,
                    "Retention rates must be between 0 and 100"
                ):
                    self.run_analysis(invalid_data)

    def test_duplicate_school_year_records(self):
        """Verify duplicate records are rejected."""

        invalid_data = pd.concat(
            [self.data, self.data.iloc[[0]]],
            ignore_index=True
        )

        with self.assertRaisesRegex(
            ValueError,
            "Duplicate school/year retention records"
        ):
            self.run_analysis(invalid_data)

    def test_unavailable_academic_year(self):
        """Verify unavailable years are rejected."""

        with self.assertRaisesRegex(
            ValueError,
            "unavailable"
        ):
            self.run_analysis(end_year="2030/31")

    def test_invalid_chronological_period(self):
        """Verify reversed academic periods are rejected."""

        with self.assertRaisesRegex(
            ValueError,
            "Start year must not be later than end year"
        ):
            self.run_analysis(
                start_year="2024/25",
                end_year="2021/22"
            )


if __name__ == "__main__":
    unittest.main()
