
"""
Automated tests for Office for Students Student Outcomes analysis.

Run:
    python -m unittest discover -s tests -p "test_ofs_analysis.py" -v
"""

import hashlib
import tempfile
import unittest
import zipfile

from pathlib import Path
from unittest.mock import patch

import pandas as pd

from analysis import ofs_outcomes_analysis as ofs


class OfSAnalysisTests(unittest.TestCase):

    def setUp(self):
        """Create controlled provider records and a temporary archive."""

        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)

        self.root = Path(self.temp_dir.name)

        self.provider = "10007144"

        self.data = pd.DataFrame([
            {
                "UKPRN_of_registering_provider": self.provider,
                "POPULATION_TYPE": "Taught",
                "INDICATOR_NAME": "Continuation",
                "MODE": "Full-time",
                "LEVEL": "First degree",
                "SPLIT_IND_TYPE": "Overall",
                "SPLIT_IND": "Overall indicator",
                "YEAR": "2019-2022",
                "SUPP_REASON": "",
                "INDICATOR_VALUE": "84.8",
                "DENOMINATOR": "14130"
            },
            {
                "UKPRN_of_registering_provider": self.provider,
                "POPULATION_TYPE": "Taught",
                "INDICATOR_NAME": "Continuation",
                "MODE": "Full-time",
                "LEVEL": "First degree",
                "SPLIT_IND_TYPE": "Overall",
                "SPLIT_IND": "Overall indicator",
                "YEAR": "2018-2021",
                "SUPP_REASON": "",
                "INDICATOR_VALUE": "83.5",
                "DENOMINATOR": "13000"
            },
            {
                "UKPRN_of_registering_provider": self.provider,
                "POPULATION_TYPE": "Taught",
                "INDICATOR_NAME": "Continuation",
                "MODE": "Part-time",
                "LEVEL": "First degree",
                "SPLIT_IND_TYPE": "Overall",
                "SPLIT_IND": "Overall indicator",
                "YEAR": "2019-2022",
                "SUPP_REASON": "",
                "INDICATOR_VALUE": "76.0",
                "DENOMINATOR": "2500"
            },
            {
                "UKPRN_of_registering_provider": self.provider,
                "POPULATION_TYPE": "Taught",
                "INDICATOR_NAME": "Continuation",
                "MODE": "Full-time",
                "LEVEL": "First degree",
                "SPLIT_IND_TYPE": "Age",
                "SPLIT_IND": "Under 21",
                "YEAR": "2019-2022",
                "SUPP_REASON": "",
                "INDICATOR_VALUE": "88.5",
                "DENOMINATOR": "6000"
            }
        ])

        self.archive = self.create_archive(self.data)

    def create_archive(
        self,
        data,
        provider=None,
        filename="student_outcomes_each_provider_test.zip"
    ):
        """Create a temporary provider-level ZIP fixture."""

        if provider is None:
            provider = self.provider

        path = self.root / filename

        with zipfile.ZipFile(path, "w") as archive:

            archive.writestr(
                f"student_outcomes__{provider}.csv",
                data.to_csv(index=False)
            )

        return path

    def run_analysis(self, archive=None, **kwargs):
        """Run analysis using a controlled local archive."""

        if archive is None:
            archive = self.archive

        parameters = {
            "provider": self.provider,
            "indicator": "Continuation",
            "population": "Taught",
            "mode": "Full-time",
            "level": "First degree",
            "year": "2019-2022",
            "archive_path": archive
        }

        parameters.update(kwargs)

        return ofs.analyse_ofs_outcomes(**parameters)

    def test_provider_file_loading(self):
        """Verify provider CSV loading from a ZIP archive."""

        data, source = ofs.load_provider_outcomes(
            self.provider,
            self.archive
        )

        self.assertEqual(len(data), 4)

        self.assertTrue(
            data[
                "UKPRN_of_registering_provider"
            ].eq(self.provider).all()
        )

        self.assertEqual(
            source["ukprn"],
            self.provider
        )

    def test_invalid_ukprn(self):
        """Verify malformed provider identifiers are rejected."""

        for provider in [
            "UEL",
            "123",
            "abcdefgh",
            "100071440"
        ]:
            with self.subTest(provider=provider):

                with self.assertRaisesRegex(
                    ValueError,
                    "eight-digit UKPRN"
                ):
                    ofs.load_provider_outcomes(
                        provider,
                        self.archive
                    )

    def test_missing_provider(self):
        """Verify missing provider files are identified."""

        with self.assertRaisesRegex(
            ValueError,
            "Expected one provider file"
        ):
            ofs.load_provider_outcomes(
                "99999999",
                self.archive
            )

    def test_provider_identifier_mismatch(self):
        """Verify incorrect provider identifiers are rejected."""

        data = self.data.copy()

        data.loc[
            0, "UKPRN_of_registering_provider"
        ] = "10000291"

        archive = self.create_archive(data)

        with self.assertRaisesRegex(
            ValueError,
            "Provider identifier mismatch"
        ):
            ofs.load_provider_outcomes(
                self.provider,
                archive
            )

    def test_invalid_dataset_schema(self):
        """Verify incomplete CSV schemas are rejected."""

        data = self.data.drop(
            columns=["INDICATOR_VALUE"]
        )

        archive = self.create_archive(data)

        with self.assertRaisesRegex(
            ValueError,
            "Unsupported OfS outcomes schema"
        ):
            ofs.load_provider_outcomes(
                self.provider,
                archive
            )

    def test_invalid_zip_archive(self):
        """Verify invalid archive files are rejected."""

        invalid_archive = self.root / "invalid.zip"

        invalid_archive.write_text(
            "This is not a ZIP file.",
            encoding="utf-8"
        )

        with self.assertRaisesRegex(
            ValueError,
            "not a valid ZIP"
        ):
            ofs.resolve_archive(invalid_archive)

    def test_statistical_dimension_filtering(self):
        """Verify exact statistical dimensions are selected."""

        result = self.run_analysis()

        data = result["data"]

        self.assertEqual(
            result["returned_records"], 1
        )

        self.assertAlmostEqual(
            float(data.iloc[0]["INDICATOR_VALUE"]),
            84.8
        )

        self.assertEqual(
            int(data.iloc[0]["DENOMINATOR"]),
            14130
        )

        self.assertEqual(
            data.iloc[0]["YEAR"],
            "2019-2022"
        )

        self.assertEqual(
            data.iloc[0]["MODE"],
            "Full-time"
        )

        self.assertEqual(
            data.iloc[0]["LEVEL"],
            "First degree"
        )

        self.assertEqual(
            data.iloc[0]["POPULATION_TYPE"],
            "Taught"
        )

    def test_case_insensitive_matching(self):
        """Verify category matching is case-insensitive."""

        result = self.run_analysis(
            indicator="continuation",
            population="TAUGHT",
            mode="full-time",
            level="FIRST DEGREE"
        )

        self.assertEqual(
            result["returned_records"], 1
        )

    def test_unsupported_statistical_dimension(self):
        """Verify unsupported categories are rejected."""

        with self.assertRaisesRegex(
            ValueError,
            "Unsupported mode"
        ):
            self.run_analysis(
                mode="Invalid study mode"
            )

    def test_overall_indicator_filtering(self):
        """Verify demographic subgroup records are excluded."""

        result = self.run_analysis()

        self.assertTrue(
            result["data"]["SPLIT_IND_TYPE"]
            .eq("Overall").all()
        )

        self.assertTrue(
            result["data"]["SPLIT_IND"]
            .eq("Overall indicator").all()
        )

        self.assertEqual(
            result["total_matching_overall_records"], 1
        )

    def test_suppressed_results_excluded(self):
        """Verify suppressed records are excluded by default."""

        data = self.data.copy()

        data.loc[
            0, "SUPP_REASON"
        ] = "Low denominator"

        archive = self.create_archive(data)

        result = self.run_analysis(archive)

        self.assertEqual(
            result["suppressed_records"], 1
        )

        self.assertEqual(
            result["returned_records"], 0
        )

    def test_include_suppressed_results(self):
        """Verify suppression flags remain visible when requested."""

        data = self.data.copy()

        data.loc[
            0, "SUPP_REASON"
        ] = "Low denominator"

        archive = self.create_archive(data)

        result = self.run_analysis(
            archive,
            include_suppressed=True
        )

        self.assertEqual(
            result["returned_records"], 1
        )

        self.assertTrue(
            result["data"].iloc[0]["is_suppressed"]
        )

        self.assertFalse(
            result["data"].iloc[0]["is_valid"]
        )

    def test_invalid_numerical_values(self):
        """Verify invalid indicator values are excluded."""

        for value in ["-1", "101", "", "Invalid"]:

            with self.subTest(value=value):

                data = self.data.copy()

                data.loc[
                    0, "INDICATOR_VALUE"
                ] = value

                archive = self.create_archive(data)

                result = self.run_analysis(archive)

                self.assertEqual(
                    result["returned_records"], 0
                )

    def test_multiple_matching_records(self):
        """Verify different cohorts are not aggregated."""

        result = self.run_analysis(year=None)

        self.assertEqual(
            result["returned_records"], 2
        )

        self.assertEqual(
            set(result["data"]["YEAR"]),
            {"2018-2021", "2019-2022"}
        )

        self.assertEqual(
            set(result["data"]["INDICATOR_VALUE"]),
            {"83.5", "84.8"}
        )

    def test_available_dimensions(self):
        """Verify available published categories are identified."""

        result = ofs.list_available_dimensions(
            self.provider,
            self.archive
        )

        available = result["available"]

        self.assertIn(
            "Continuation",
            available["indicators"]
        )

        self.assertIn(
            "Full-time",
            available["modes"]
        )

        self.assertIn(
            "Part-time",
            available["modes"]
        )

        self.assertIn(
            "First degree",
            available["levels"]
        )

        self.assertIn(
            "2019-2022",
            available["years"]
        )

    def test_source_provenance(self):
        """Verify official source metadata and archive hash."""

        result = self.run_analysis()

        expected_hash = hashlib.sha256(
            self.archive.read_bytes()
        ).hexdigest()

        self.assertEqual(
            result["publisher"],
            "Office for Students"
        )

        self.assertEqual(
            result["source_type"],
            "official_public_data"
        )

        self.assertEqual(
            result["ukprn"],
            self.provider
        )

        self.assertEqual(
            result["archive_sha256"],
            expected_hash
        )

        self.assertEqual(
            result["acquisition_method"],
            "cached_official_archive"
        )

        self.assertEqual(
            result["source_file"],
            f"student_outcomes__{self.provider}.csv"
        )

    def test_missing_archive(self):
        """Verify missing archive files are identified."""

        with self.assertRaisesRegex(
            FileNotFoundError,
            "archive not found"
        ):
            ofs.resolve_archive(
                self.root / "missing.zip"
            )

    def test_multiple_cached_archives(self):
        """Verify ambiguous release selection is rejected."""

        self.create_archive(
            self.data,
            filename=(
                "student_outcomes_each_provider_second.zip"
            )
        )

        with patch.object(
            ofs,
            "OUTCOMES_CACHE",
            self.root
        ):
            with self.assertRaisesRegex(
                ValueError,
                "Multiple OfS outcomes releases"
            ):
                ofs.resolve_archive()


if __name__ == "__main__":
    unittest.main()
