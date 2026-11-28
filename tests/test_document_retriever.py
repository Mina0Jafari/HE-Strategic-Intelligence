
"""
Automated tests for document ingestion, chunking,
vector indexing and semantic retrieval.

Run:
    python -m unittest discover -s tests -p "test_document_retriever.py" -v

The production ChromaDB collection is not modified.
"""

import tempfile
import unittest

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import document_retriever as retriever


class DocumentRetrieverTests(unittest.TestCase):

    def setUp(self):
        """Create an isolated temporary project directory."""

        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)

        self.root = Path(self.temp_dir.name)

        self.data_dir = self.root / "data"
        self.data_dir.mkdir()

        self.external_dir = self.data_dir / "external"
        self.external_dir.mkdir()

    def test_short_document_chunking(self):
        """Verify short documents return a single chunk."""

        result = retriever.split_text_into_chunks(
            "Student retention",
            chunk_size=100,
            chunk_overlap=10
        )

        self.assertEqual(
            result,
            ["Student retention"]
        )

    def test_long_document_chunking(self):
        """Verify longer documents are split correctly."""

        result = retriever.split_text_into_chunks(
            "ABCDEFGHIJKL",
            chunk_size=5,
            chunk_overlap=0
        )

        self.assertEqual(
            result,
            ["ABCDE", "FGHIJ", "KL"]
        )

    def test_chunk_overlap(self):
        """Verify adjacent chunks overlap correctly."""

        result = retriever.split_text_into_chunks(
            "ABCDEFGHIJKL",
            chunk_size=5,
            chunk_overlap=2
        )

        self.assertEqual(
            result,
            ["ABCDE", "DEFGH", "GHIJK", "JKL"]
        )

        for first, second in zip(
            result,
            result[1:]
        ):
            self.assertEqual(
                first[-2:],
                second[:2]
            )

    def test_maximum_chunk_length(self):
        """Verify the configured chunk limit."""

        result = retriever.split_text_into_chunks(
            "A" * 3500,
            chunk_size=1200,
            chunk_overlap=200
        )

        self.assertTrue(
            all(
                len(chunk) <= 1200
                for chunk in result
            )
        )

        self.assertEqual(
            len(result),
            4
        )

    def test_empty_document(self):
        """Verify empty documents return no chunks."""

        result = retriever.split_text_into_chunks("")

        self.assertEqual(
            result,
            []
        )

    def test_whitespace_only_document(self):
        """Verify whitespace-only chunks are excluded."""

        result = retriever.split_text_into_chunks(
            " " * 100,
            chunk_size=20,
            chunk_overlap=5
        )

        self.assertEqual(
            result,
            []
        )

    def test_zero_chunk_size(self):
        """Verify a zero chunk size is rejected."""

        with self.assertRaisesRegex(
            ValueError,
            "chunk_size must be positive"
        ):
            retriever.split_text_into_chunks(
                "Example",
                chunk_size=0,
                chunk_overlap=0
            )

    def test_negative_chunk_size(self):
        """Verify a negative chunk size is rejected."""

        with self.assertRaisesRegex(
            ValueError,
            "chunk_size must be positive"
        ):
            retriever.split_text_into_chunks(
                "Example",
                chunk_size=-10,
                chunk_overlap=0
            )

    def test_invalid_overlap(self):
        """Verify unsupported overlaps are rejected."""

        for overlap in [-1, 10, 11]:

            with self.subTest(overlap=overlap):

                with self.assertRaisesRegex(
                    ValueError,
                    "chunk_overlap must be between"
                ):
                    retriever.split_text_into_chunks(
                        "Example text",
                        chunk_size=10,
                        chunk_overlap=overlap
                    )

    def test_text_section_extraction(self):
        """Verify text documents are separated by headings."""

        path = self.data_dir / "institutional_performance.txt"

        path.write_text(
            "Example institutional report\n"
            "\n"
            "STUDENT RETENTION\n"
            "Retention declined by seven percentage points.\n"
            "\n"
            "STUDENT SATISFACTION\n"
            "Student satisfaction improved.\n"
            "\n"
            "FINANCIAL PERFORMANCE\n"
            "Financial pressures remain.\n"
            "\n"
            "STRATEGIC PRIORITIES\n"
            "Improve student support.\n",
            encoding="utf-8"
        )

        with patch.object(
            retriever,
            "TEXT_FILE",
            path
        ):
            result = retriever.load_text_sections()

        self.assertEqual(
            [item["heading"] for item in result],
            [
                "DOCUMENT INFORMATION",
                "STUDENT RETENTION",
                "STUDENT SATISFACTION",
                "FINANCIAL PERFORMANCE",
                "STRATEGIC PRIORITIES"
            ]
        )

        self.assertIn(
            "seven percentage points",
            result[1]["text"]
        )

    def test_pdf_document_extraction(self):
        """Verify PDF page and chunk information."""

        pdf = self.data_dir / "example.pdf"
        pdf.touch()

        page = Mock()
        page.extract_text.return_value = "ABCDEFGHIJKL"

        reader = SimpleNamespace(
            pages=[page]
        )

        with (
            patch.object(
                retriever,
                "BASE_DIR",
                self.root
            ),
            patch.object(
                retriever,
                "PdfReader",
                return_value=reader
            )
        ):
            result = retriever.load_pdf_documents(
                chunk_size=5,
                chunk_overlap=0
            )

        self.assertEqual(
            len(result),
            3
        )

        self.assertEqual(
            result[0]["source"],
            "example.pdf"
        )

        self.assertEqual(
            result[0]["section"],
            "Page 1"
        )

        self.assertEqual(
            result[0]["page_number"],
            1
        )

        self.assertEqual(
            result[2]["chunk_number"],
            3
        )

        self.assertEqual(
            result[0]["content"],
            "ABCDE"
        )

    def test_empty_pdf_pages(self):
        """Verify pages without extractable text are ignored."""

        pdf = self.data_dir / "empty.pdf"
        pdf.touch()

        pages = []

        for content in [None, "", "   "]:

            page = Mock()
            page.extract_text.return_value = content
            pages.append(page)

        reader = SimpleNamespace(
            pages=pages
        )

        with (
            patch.object(
                retriever,
                "BASE_DIR",
                self.root
            ),
            patch.object(
                retriever,
                "PdfReader",
                return_value=reader
            )
        ):
            result = retriever.load_pdf_documents()

        self.assertEqual(
            result,
            []
        )

    def test_external_text_ingestion(self):
        """Verify external content and provenance."""

        path = self.external_dir / "example_policy.txt"

        path.write_text(
            "Higher education policy guidance.",
            encoding="utf-8"
        )

        inventory = (
            self.root / "external_source_inventory.csv"
        )

        inventory.write_text(
            "source_id,url\n"
            "example_policy,"
            "https://example.org/policy\n",
            encoding="utf-8"
        )

        with patch.object(
            retriever,
            "BASE_DIR",
            self.root
        ):
            result = retriever.load_external_records()

        self.assertEqual(
            len(result),
            1
        )

        self.assertEqual(
            result[0]["source"],
            "example_policy.txt"
        )

        self.assertEqual(
            result[0]["section"],
            "Text"
        )

        self.assertEqual(
            result[0]["source_url"],
            "https://example.org/policy"
        )

        self.assertIn(
            "Higher education policy guidance",
            result[0]["content"]
        )

    def test_external_html_ingestion(self):
        """Verify HTML main content is extracted."""

        path = self.external_dir / "example.html"

        path.write_text(
            "<html>"
            "<body>"
            "<header>Page header</header>"
            "<nav>Navigation links</nav>"
            "<main>"
            "<h1>University policy</h1>"
            "<p>Student support guidance.</p>"
            "<script>Unwanted script</script>"
            "</main>"
            "<footer>Page footer</footer>"
            "</body>"
            "</html>",
            encoding="utf-8"
        )

        with patch.object(
            retriever,
            "BASE_DIR",
            self.root
        ):
            result = retriever.load_external_records()

        content = result[0]["content"]

        self.assertIn(
            "University policy",
            content
        )

        self.assertIn(
            "Student support guidance",
            content
        )

        for unwanted in [
            "Navigation links",
            "Page header",
            "Page footer",
            "Unwanted script"
        ]:
            self.assertNotIn(
                unwanted,
                content
            )

    def test_unsupported_external_file(self):
        """Verify unsupported external files are ignored."""

        path = self.external_dir / "example.bin"

        path.write_bytes(b"Unsupported data")

        with patch.object(
            retriever,
            "BASE_DIR",
            self.root
        ):
            result = retriever.load_external_records()

        self.assertEqual(
            result,
            []
        )

    def test_vector_database_indexing(self):
        """Verify all four evidence types are indexed."""

        text_sections = [
            {
                "heading": "STUDENT RETENTION",
                "text": "Simulated retention evidence."
            }
        ]

        excel_records = [
            {
                "source": "institutional_performance.xlsx",
                "worksheet": "Student Retention",
                "row_number": 2,
                "content": "Simulated retention row."
            }
        ]

        pdf_records = [
            {
                "source": "annual_report.pdf",
                "section": "Page 1",
                "page_number": 1,
                "chunk_number": 1,
                "content": "Public annual report evidence."
            }
        ]

        external_records = [
            {
                "source": "policy.txt",
                "section": "Text",
                "chunk_number": 1,
                "source_url": "https://example.org/policy",
                "content": "Public policy evidence."
            }
        ]

        collection = Mock()

        with (
            patch.object(
                retriever.chromadb,
                "PersistentClient"
            ) as client,
            patch.object(
                retriever,
                "load_text_sections",
                return_value=text_sections
            ),
            patch.object(
                retriever,
                "load_excel_workbook",
                return_value={}
            ),
            patch.object(
                retriever,
                "prepare_records",
                return_value=excel_records
            ),
            patch.object(
                retriever,
                "load_pdf_documents",
                return_value=pdf_records
            ),
            patch.object(
                retriever,
                "load_external_records",
                return_value=external_records
            )
        ):

            client.return_value.get_or_create_collection.return_value = (
                collection
            )

            result = retriever.create_vector_database(
                rebuild=False
            )

        self.assertIs(
            result,
            collection
        )

        collection.upsert.assert_called_once()

        arguments = collection.upsert.call_args.kwargs

        self.assertEqual(
            len(arguments["ids"]),
            4
        )

        self.assertEqual(
            len(set(arguments["ids"])),
            4
        )

        self.assertEqual(
            len(arguments["documents"]),
            4
        )

        self.assertEqual(
            len(arguments["metadatas"]),
            4
        )

        metadata = arguments["metadatas"]

        self.assertEqual(
            [item["source_type"] for item in metadata],
            ["text", "excel", "pdf", "external"]
        )

        self.assertEqual(
            [item["data_type"] for item in metadata],
            ["simulated", "simulated", "public", "public"]
        )

        self.assertEqual(
            metadata[3]["source_url"],
            "https://example.org/policy"
        )

        client.return_value.delete_collection.assert_not_called()

    def test_invalid_search_question(self):
        """Verify empty and invalid questions are rejected."""

        for question in ["", " ", None, 123]:

            with self.subTest(question=question):

                with self.assertRaisesRegex(
                    ValueError,
                    "A non-empty question is required"
                ):
                    retriever.search_documents(question)

    def test_invalid_retrieval_depth(self):
        """Verify unsupported retrieval depths are rejected."""

        for depth in [0, -1, 1.5, "3", None]:

            with self.subTest(depth=depth):

                with self.assertRaisesRegex(
                    ValueError,
                    "n_results must be a positive integer"
                ):
                    retriever.search_documents(
                        "Student retention",
                        n_results=depth
                    )

    def mock_collection(
        self,
        count=2,
        results=None
    ):
        """Create controlled vector search results."""

        collection = Mock()
        collection.count.return_value = count

        if results is None:

            results = {
                "documents": [[
                    "First evidence passage.",
                    "Second evidence passage."
                ]],
                "metadatas": [[
                    {
                        "source": "annual_report.pdf",
                        "section": "Page 5",
                        "page_number": 5,
                        "chunk_number": 2,
                        "source_type": "pdf",
                        "data_type": "public",
                        "row_number": 0,
                        "source_url": "https://example.org/report"
                    },
                    {
                        "source": "institutional.xlsx",
                        "section": "Student Retention",
                        "source_type": "excel",
                        "data_type": "simulated",
                        "row_number": 4
                    }
                ]],
                "distances": [[0.2, 0.5]]
            }

        collection.query.return_value = results

        return collection

    def run_search(
        self,
        collection,
        question="Student retention",
        n_results=3
    ):
        """Execute retrieval with a mocked ChromaDB collection."""

        with patch.object(
            retriever.chromadb,
            "PersistentClient"
        ) as client:

            client.return_value.get_collection.return_value = (
                collection
            )

            return retriever.search_documents(
                question,
                n_results=n_results
            )

    def test_empty_vector_collection(self):
        """Verify empty collections return no evidence."""

        collection = self.mock_collection(
            count=0
        )

        result = self.run_search(collection)

        self.assertEqual(
            result,
            []
        )

        collection.query.assert_not_called()

    def test_missing_vector_collection(self):
        """Verify missing collections produce a clear error."""

        with patch.object(
            retriever.chromadb,
            "PersistentClient"
        ) as client:

            client.return_value.get_collection.side_effect = (
                retriever.chromadb.errors.NotFoundError(
                    "Collection not found"
                )
            )

            with self.assertRaisesRegex(
                RuntimeError,
                "Evidence collection not found"
            ):
                retriever.search_documents(
                    "Student retention"
                )

    def test_retrieval_depth_restriction(self):
        """Verify requested depth cannot exceed collection size."""

        collection = self.mock_collection(
            count=2
        )

        result = self.run_search(
            collection,
            n_results=8
        )

        collection.query.assert_called_once_with(
            query_texts=["Student retention"],
            n_results=2
        )

        self.assertEqual(
            len(result),
            2
        )

    def test_retrieved_evidence_metadata(self):
        """Verify evidence content and source metadata."""

        collection = self.mock_collection()

        result = self.run_search(collection)

        first = result[0]

        self.assertEqual(
            first["text"],
            "First evidence passage."
        )

        self.assertEqual(
            first["source"],
            "annual_report.pdf"
        )

        self.assertEqual(
            first["section"],
            "Page 5"
        )

        self.assertEqual(
            first["page_number"],
            5
        )

        self.assertEqual(
            first["chunk_number"],
            2
        )

        self.assertEqual(
            first["source_type"],
            "pdf"
        )

        self.assertEqual(
            first["data_type"],
            "public"
        )

        self.assertEqual(
            first["source_url"],
            "https://example.org/report"
        )

        self.assertAlmostEqual(
            first["distance"],
            0.2
        )

    def test_retrieved_evidence_ordering(self):
        """Verify the vector search ranking is preserved."""

        collection = self.mock_collection()

        result = self.run_search(collection)

        self.assertEqual(
            [item["distance"] for item in result],
            [0.2, 0.5]
        )

        self.assertEqual(
            result[0]["source"],
            "annual_report.pdf"
        )

        self.assertEqual(
            result[1]["source"],
            "institutional.xlsx"
        )

    def test_missing_optional_metadata(self):
        """Verify optional metadata receives safe defaults."""

        results = {
            "documents": [["Example evidence"]],
            "metadatas": [[
                {
                    "source": "example.txt",
                    "section": "Text",
                    "source_type": "text",
                    "row_number": 0
                }
            ]],
            "distances": [[0.3]]
        }

        collection = self.mock_collection(
            count=1,
            results=results
        )

        result = self.run_search(collection)

        self.assertEqual(
            result[0]["page_number"],
            0
        )

        self.assertEqual(
            result[0]["chunk_number"],
            0
        )

        self.assertEqual(
            result[0]["source_url"],
            ""
        )

        self.assertEqual(
            result[0]["data_type"],
            "unknown"
        )


if __name__ == "__main__":
    unittest.main()
