import unittest
from io import BytesIO

from docx import Document
from report_export import build_word_report


class TestReportExport(unittest.TestCase):
    """Verify local Word report generation and evidence transparency."""

    def setUp(self):
        self.question = "How does UEL perform against the UK NSS aggregate?"
        self.result = {
            "status": "completed",
            "report": (
                "## Executive Summary\n"
                "This is a **sample finding**.\n"
                "- Review student experience.\n\n"
                "| Indicator | Difference |\n"
                "| --- | --- |\n"
                "| Q14 | +13.6 pp |\n"
            ),
            "total_seconds": 25.5,
            "warnings": [],
            "evidence": [
                {
                    "source_id": "Source 1",
                    "document": "NSS26_Summary_Taught_Full-time.xlsx",
                    "section": "NSS All_subjects comparison",
                    "data_type": "official_public_data",
                    "source_url": "https://example.org/nss-test-source",
                    "content": "Sample public evidence for testing."
                }
            ]
        }

    def export_document(self):
        return Document(BytesIO(build_word_report(self.result, self.question)))

    def document_text(self, document):
        return "\n".join(p.text for p in document.paragraphs)

    def test_word_document_generation(self):
        """UT181: Generate a readable DOCX with formatted report content."""
        document = self.export_document()
        text = self.document_text(document)
        self.assertIn("Strategic Intelligence Report", text)
        self.assertIn("Executive Summary", text)
        self.assertTrue(any(p.text == "Executive Summary" and p.style.name.startswith("Heading") for p in document.paragraphs))
        self.assertTrue(any(r.text == "sample finding" and r.bold for p in document.paragraphs for r in p.runs))
        self.assertTrue(any(p.text == "Review student experience." and p.style.name == "List Bullet" for p in document.paragraphs))

    def test_submitted_question_included(self):
        """UT182: Preserve the submitted strategic question."""
        text = self.document_text(self.export_document())
        self.assertIn(self.question, text)

    def test_execution_metrics_included(self):
        """UT183: Preserve execution time and evidence count."""
        text = self.document_text(self.export_document())
        self.assertIn("Execution time: 25.50 seconds", text)
        self.assertIn("Evidence records: 1", text)

    def test_markdown_table_conversion(self):
        """UT184: Convert a supported Markdown table into a Word table."""
        document = self.export_document()
        self.assertEqual(len(document.tables), 1)
        table = document.tables[0]
        self.assertEqual(len(table.rows), 2)
        self.assertEqual(len(table.columns), 2)
        self.assertEqual(table.cell(0, 0).text, "Indicator")
        self.assertEqual(table.cell(1, 0).text, "Q14")
        self.assertEqual(table.cell(1, 1).text, "+13.6 pp")

    def test_retrieval_warnings_preserved(self):
        """UT185: Include retrieval warnings without duplication."""
        warning = "The requested comparison is not supported."
        self.result["warnings"] = [warning, warning]
        text = self.document_text(self.export_document())
        self.assertIn("Retrieval warnings", text)
        self.assertEqual(text.count(warning), 1)

    def test_simulated_data_transparency_notice(self):
        """UT186: Include a transparency notice for simulated evidence."""
        for data_type in ("simulated", "simulated_institutional_data"):
            with self.subTest(data_type=data_type):
                self.result["evidence"][0]["data_type"] = data_type
                text = self.document_text(self.export_document())
                self.assertIn("Data transparency:", text)
                self.assertIn("simulated internal evidence", text)

    def test_no_simulation_notice_for_public_evidence(self):
        """UT187: Avoid adding a simulation notice to public-only exports."""
        text = self.document_text(self.export_document())
        self.assertNotIn("Data transparency:", text)

    def test_evidence_provenance_and_source_urls(self):
        """UT188: Preserve the evidence register and source metadata."""
        text = self.document_text(self.export_document())
        self.assertIn("Evidence provenance register", text)
        for field in ("source_id", "document", "section", "data_type", "source_url"):
            self.assertIn(self.result["evidence"][0][field], text)


if __name__ == "__main__":
    unittest.main()
