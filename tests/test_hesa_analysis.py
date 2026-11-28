
"""
Automated tests for HESA provider-enrolment analysis.

Run:
    python -m unittest discover -s tests -p "test_hesa_analysis.py" -v
"""

import csv
import hashlib
import tempfile
import unittest

from pathlib import Path

from analysis import hesa_analysis as hesa


class HESAAnalysisTests(unittest.TestCase):

    def setUp(self):
        """Create controlled HESA provider-enrolment records."""

        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)

        self.root = Path(self.temp_dir.name)

        self.columns = [
            "UKPRN",
            "HE provider",
            "Level of study",
            "Mode of study",
            "Country of HE provider",
            "Region of HE provider",
            "Permanent address",
            "Number"
        ]

        self.rows = [
            [
                "10007144", "University of East London",
                "All", "All", "All", "All",
                "Total", "25000"
            ],
            [
                "10007144", "University of East London",
                "All", "All", "All", "All",
                "England", "18000"
            ],
            [
                "10007144", "University of East London",
                "All", "All", "All", "All",
                "Total UK", "20000"
            ],
            [
                "10007144", "University of East London",
                "All", "All", "All", "London",
                "Total", "25000"
            ],
            [
                "10007144", "University of East London",
                "Undergraduate", "All", "All", "All",
                "Total", "18000"
            ],
            [
                "10007144", "University of East London",
                "All", "Full-time", "All", "All",
                "Total", "21000"
            ],
            [
                "10000291", "Anglia Ruskin University",
                "All", "All", "All", "All",
                "Total", "34370"
            ]
        ]

        self.dataset = self.create_dataset()

    def create_dataset(
        self,
        rows=None,
        year="2024/25",
        filename="hesa_test.csv"
    ):
        """Create a temporary HESA CSV fixture."""

        if rows is None:
            rows = self.rows

        path = self.root / filename

        metadata = [
            ["Title", "HESA provider statistics"],
            ["Data source", "HESA"],
            [
                "Data file canonical link",
                "https://www.hesa.ac.uk/example.csv"
            ],
            [
                "Data source link",
                "https://www.hesa.ac.uk/example"
            ],
            ["Licence", "Test licence"],
            ["Last updated", "2026-01-01"]
        ]

        if year is not None:
            metadata.append(
                ["Academic years", year]
            )

        with path.open(
            "w",
            encoding="utf-8",
            newline=""
        ) as file:

            writer = csv.writer(file)

            for record in metadata:
                writer.writerow(
                    record + [""] * (8 - len(record))
                )

            writer.writerow([])
            writer.writerow(self.columns)
            writer.writerows(rows)

        return path

    def run_analysis(self, dataset=None, **kwargs):
        """Run analysis using a controlled local dataset."""

        if dataset is None:
            dataset = self.dataset

        parameters = {
            "provider": "10007144",
            "academic_year": "2024/25",
            "level": "All",
            "mode": "All",
            "dataset_path": dataset
        }

        parameters.update(kwargs)

        return hesa.analyse_hesa_enrolments(
            **parameters
        )

    def test_provider_resolution_by_ukprn(self):
        """Verify provider identification by UKPRN."""

        result = self.run_analysis(
            provider="10000291"
        )

        self.assertEqual(
            result["provider"],
            "Anglia Ruskin University"
        )

        self.assertEqual(
            result["ukprn"],
            "10000291"
        )

        self.assertEqual(
            result["enrolments"],
            34370
        )

    def test_provider_resolution_by_name(self):
        """Verify case-insensitive provider matching."""

        result = self.run_analysis(
            provider="university of east london"
        )

        self.assertEqual(
            result["ukprn"],
            "10007144"
        )

    def test_unknown_provider(self):
        """Verify unknown or partial names are rejected."""

        for provider in [
            "99999999",
            "Example Invalid University",
            "East London"
        ]:

            with self.subTest(provider=provider):

                with self.assertRaisesRegex(
                    ValueError,
                    "Could not uniquely resolve provider"
                ):
                    self.run_analysis(
                        provider=provider
                    )

    def test_empty_provider(self):
        """Verify a provider identifier is required."""

        with self.assertRaisesRegex(
            ValueError,
            "A provider name or UKPRN is required"
        ):
            self.run_analysis(provider=" ")

    def test_ambiguous_provider(self):
        """Verify ambiguous provider names are rejected."""

        rows = self.rows + [
            [
                "99999999",
                "University of East London",
                "All", "All", "All", "All",
                "Total", "5000"
            ]
        ]

        dataset = self.create_dataset(rows=rows)

        with self.assertRaisesRegex(
            ValueError,
            "Could not uniquely resolve provider"
        ):
            self.run_analysis(
                dataset,
                provider="University of East London"
            )

    def test_enrolment_count_accuracy(self):
        """Verify the selected published total."""

        result = self.run_analysis()

        self.assertEqual(
            result["enrolments"],
            25000
        )

        self.assertIsInstance(
            result["enrolments"],
            int
        )

    def test_overlapping_subtotals(self):
        """Verify overlapping totals are not added."""

        result = self.run_analysis()

        incorrect_total = (
            25000 + 18000 + 20000 + 25000
        )

        self.assertEqual(
            result["enrolments"],
            25000
        )

        self.assertNotEqual(
            result["enrolments"],
            incorrect_total
        )

    def test_study_level_filtering(self):
        """Verify exact study-level filtering."""

        result = self.run_analysis(
            level="Undergraduate"
        )

        self.assertEqual(
            result["enrolments"],
            18000
        )

        self.assertEqual(
            result["level"],
            "Undergraduate"
        )

    def test_study_mode_filtering(self):
        """Verify case-insensitive study-mode filtering."""

        result = self.run_analysis(
            mode="full-time"
        )

        self.assertEqual(
            result["enrolments"],
            21000
        )

        self.assertEqual(
            result["mode"],
            "Full-time"
        )

    def test_unsupported_dimensions(self):
        """Verify unavailable statistical dimensions."""

        scenarios = [
            {"level": "Invalid level"},
            {"mode": "Invalid mode"},
            {
                "level": "Undergraduate",
                "mode": "Full-time"
            }
        ]

        for parameters in scenarios:

            with self.subTest(parameters=parameters):

                with self.assertRaisesRegex(
                    ValueError,
                    "Expected exactly one published total"
                ):
                    self.run_analysis(**parameters)

    def test_academic_year_validation(self):
        """Verify requested and published years match."""

        with self.assertRaisesRegex(
            ValueError,
            "selected dataset covers 2024/25"
        ):
            self.run_analysis(
                academic_year="2030/31"
            )

    def test_missing_academic_year_metadata(self):
        """Verify missing publication years are rejected."""

        dataset = self.create_dataset(year=None)

        with self.assertRaisesRegex(
            ValueError,
            "Missing published academic year metadata"
        ):
            self.run_analysis(dataset)

    def test_multiple_year_dataset(self):
        """Verify multi-year metadata is rejected."""

        dataset = self.create_dataset(
            year="2023/24, 2024/25"
        )

        with self.assertRaisesRegex(
            ValueError,
            "requires a single-year provider dataset"
        ):
            self.run_analysis(dataset)

    def test_duplicate_published_totals(self):
        """Verify duplicate totals are rejected."""

        rows = self.rows + [
            self.rows[0].copy()
        ]

        dataset = self.create_dataset(rows=rows)

        with self.assertRaisesRegex(
            ValueError,
            "Expected exactly one published total"
        ):
            self.run_analysis(dataset)

    def test_invalid_enrolment_counts(self):
        """Verify suppressed and invalid counts."""

        for value in ["", "..", "-1", "25.5", "Invalid"]:

            with self.subTest(value=value):

                rows = [
                    row.copy()
                    for row in self.rows
                ]

                rows[0][-1] = value

                dataset = self.create_dataset(
                    rows=rows
                )

                with self.assertRaisesRegex(
                    ValueError,
                    "missing, suppressed or not a valid integer"
                ):
                    self.run_analysis(dataset)

    def test_missing_dataset(self):
        """Verify missing dataset files are identified."""

        with self.assertRaisesRegex(
            FileNotFoundError,
            "HESA dataset not found"
        ):
            self.run_analysis(
                self.root / "missing.csv"
            )

    def test_available_provider_listing(self):
        """Verify providers are unique and sorted."""

        providers = hesa.list_hesa_providers(
            self.dataset
        )

        self.assertEqual(
            len(providers),
            2
        )

        self.assertEqual(
            providers[0]["provider"],
            "Anglia Ruskin University"
        )

        self.assertEqual(
            providers[1]["provider"],
            "University of East London"
        )

    def test_source_provenance(self):
        """Verify publication and acquisition metadata."""

        result = self.run_analysis(
            acquisition_method="local_fallback"
        )

        expected_hash = hashlib.sha256(
            self.dataset.read_bytes()
        ).hexdigest()

        self.assertEqual(
            result["publisher"],
            "HESA"
        )

        self.assertEqual(
            result["source_type"],
            "official_public_data"
        )

        self.assertEqual(
            result["academic_year"],
            "2024/25"
        )

        self.assertEqual(
            result["source_url"],
            "https://www.hesa.ac.uk/example.csv"
        )

        self.assertEqual(
            result["source_page"],
            "https://www.hesa.ac.uk/example"
        )

        self.assertEqual(
            result["source_file"],
            self.dataset.name
        )

        self.assertEqual(
            result["licence"],
            "Test licence"
        )

        self.assertEqual(
            result["last_updated"],
            "2026-01-01"
        )

        self.assertEqual(
            result["sha256"],
            expected_hash
        )

        self.assertEqual(
            result["acquisition_method"],
            "local_fallback"
        )


if __name__ == "__main__":
    unittest.main()
