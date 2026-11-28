
"""
Automated tests for the four-agent strategic intelligence framework.

Run:
    python -m unittest discover -s tests -p "test_agents.py" -v

All language model responses and external acquisitions are mocked.
"""

import unittest

from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pandas as pd

from agents import retrieval_agent as retrieval
from agents import analysis_agent as analysis
from agents import reporting_agent as reporting
from agents import orchestrator_agent as orchestrator


# ==========================================
# RETRIEVAL AGENT TESTS
# ==========================================

class RetrievalAgentTests(unittest.TestCase):

    def setUp(self):

        self.agent = retrieval.RetrievalAgent(top_k=3)

        self.document = {
            "source": "annual_report.pdf",
            "section": "Page 5",
            "text": "Student support is a strategic priority.",
            "distance": 0.25,
            "source_type": "pdf",
            "data_type": "public",
            "page_number": 5,
            "row_number": 0,
            "source_url": ""
        }

        self.uel = {
            "provider": "University of East London",
            "ukprn": "10007144"
        }

        self.aru = {
            "provider": "Anglia Ruskin University",
            "ukprn": "10000291"
        }

    def make_plan(self, sources=None, providers=None):

        return {
            "sources": (
                sources if sources is not None
                else ["institutional"]
            ),
            "providers": (
                providers if providers is not None
                else []
            ),
            "indicator": None,
            "population": None,
            "mode": None,
            "level": None,
            "year": None,
            "usage": {
                "input_tokens": 200,
                "output_tokens": 50
            }
        }

    def test_invalid_question(self):

        for question in ["", " ", None, 123]:

            with self.subTest(question=question):

                with self.assertRaisesRegex(
                    ValueError,
                    "A strategic question is required"
                ):
                    self.agent.run(question)

    def test_academic_year_extraction(self):

        result = retrieval.extract_academic_years(
            "Compare 2024/25 with 2021/22 and 2024/25."
        )

        self.assertEqual(
            result,
            ["2021/22", "2024/25"]
        )

    def test_retention_question_detection(self):

        self.assertTrue(
            retrieval.wants_retention_analysis(
                "Compare school retention trends."
            )
        )

        self.assertFalse(
            retrieval.wants_retention_analysis(
                "Describe university financial performance."
            )
        )

    def test_nss_question_detection(self):

        self.assertTrue(
            retrieval.wants_nss_analysis(
                "What does the NSS show?"
            )
        )

        self.assertTrue(
            retrieval.wants_nss_analysis(
                "Analyse the National Student Survey."
            )
        )

        self.assertFalse(
            retrieval.wants_nss_analysis(
                "Analyse financial performance."
            )
        )

    def test_nss_parameter_extraction(self):

        result = retrieval.get_nss_parameters(
            "Compare NSS Q7 for first degree students."
        )

        self.assertEqual(
            result["level"],
            "First degree"
        )

        self.assertEqual(
            result["question_filter"],
            "Q07:"
        )

        self.assertIsNone(
            result["comparison_provider"]
        )

        theme = retrieval.get_nss_parameters(
            "Compare NSS Theme 3."
        )

        self.assertEqual(
            theme["question_filter"],
            "Theme 3:"
        )

    def test_explicit_ofs_dimensions(self):

        plan = {
            "population": "Taught",
            "mode": "Full-time",
            "level": "FirstDegree"
        }

        result = retrieval.explicit_ofs_dimensions(
            "Compare taught full-time first-degree "
            "continuation for 2019-2022.",
            plan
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

        self.assertEqual(
            result["year"],
            "2019-2022"
        )

    def test_unrequested_ofs_dimensions(self):

        plan = {
            "population": "Taught",
            "mode": "Full-time",
            "level": "FirstDegree"
        }

        result = retrieval.explicit_ofs_dimensions(
            "Compare student continuation rates.",
            plan
        )

        for field in [
            "population",
            "mode",
            "level",
            "year"
        ]:
            self.assertIsNone(result[field])

    def test_unsupported_ofs_academic_year(self):

        result = retrieval.explicit_ofs_dimensions(
            "Show continuation rates for 2024/25.",
            {}
        )

        self.assertTrue(
            result["unsupported_year"]
        )

        self.assertIsNone(
            result["year"]
        )

    def test_govuk_url_validation(self):

        url = retrieval.govuk_url_in_question(
            "Analyse https://www.gov.uk/government/"
            "publications/example-guidance."
        )

        self.assertEqual(
            url,
            "https://www.gov.uk/government/"
            "publications/example-guidance"
        )

        self.assertIsNone(
            retrieval.govuk_url_in_question(
                "Analyse https://example.org/policy"
            )
        )

        self.assertIsNone(
            retrieval.govuk_url_in_question(
                "Analyse http://www.gov.uk/policy"
            )
        )

    def test_semantic_evidence_construction(self):

        question = "What are the strategic priorities?"

        with (
            patch.object(
                retrieval,
                "plan_question",
                return_value=self.make_plan()
            ),
            patch.object(
                retrieval,
                "search_documents",
                return_value=[self.document]
            ) as search
        ):

            result = self.agent.run(question)

        search.assert_called_once_with(
            question=question,
            n_results=3
        )

        self.assertEqual(
            result["evidence_count"],
            1
        )

        evidence = result["evidence"][0]

        self.assertEqual(
            evidence["source_id"],
            "Source 1"
        )

        self.assertEqual(
            evidence["document"],
            "annual_report.pdf"
        )

        self.assertEqual(
            evidence["content"],
            self.document["text"]
        )

        self.assertEqual(
            evidence["data_type"],
            "public"
        )

        self.assertEqual(
            result["planning_usage"]["input_tokens"],
            200
        )

    def test_provider_specific_semantic_suppression(self):

        plan = self.make_plan(
            sources=["hesa", "institutional"],
            providers=[self.aru]
        )

        with (
            patch.object(
                retrieval,
                "plan_question",
                return_value=plan
            ),
            patch.object(
                retrieval,
                "search_documents"
            ) as search,
            patch.object(
                retrieval,
                "acquire_hesa_provider_dataset",
                side_effect=RuntimeError(
                    "Simulated acquisition failure"
                )
            )
        ):

            result = self.agent.run(
                "Show student enrolments at "
                "Anglia Ruskin University."
            )

        search.assert_not_called()

        self.assertEqual(
            result["evidence_count"],
            0
        )

        self.assertTrue(
            any(
                "HESA acquisition failed" in warning
                for warning in result["warnings"]
            )
        )

    def test_simulated_retention_provenance(self):

        plan = self.make_plan(
            sources=["institutional", "ofs_outcomes"]
        )

        data = pd.DataFrame({
            "School": ["ACE"],
            "2021/22": [91],
            "2024/25": [84],
            "Change (pp)": [-7]
        })

        with (
            patch.object(
                retrieval,
                "plan_question",
                return_value=plan
            ),
            patch.object(
                retrieval,
                "search_documents",
                return_value=[]
            ),
            patch.object(
                retrieval,
                "analyse_retention",
                return_value=data
            ) as retention,
            patch.object(
                retrieval,
                "analyse_ofs_outcomes"
            ) as ofs
        ):

            result = self.agent.run(
                "Compare simulated school retention "
                "between 2021/22 and 2024/25."
            )

        retention.assert_called_once_with(
            start_year="2021/22",
            end_year="2024/25"
        )

        ofs.assert_not_called()

        self.assertEqual(
            result["evidence_count"],
            1
        )

        evidence = result["evidence"][0]

        self.assertEqual(
            evidence["data_type"],
            "simulated_institutional_data"
        )

        self.assertIn(
            "NOT University of East London",
            evidence["content"]
        )

        self.assertTrue(
            evidence["is_calculated"]
        )

    def test_unsupported_nss_year(self):

        plan = self.make_plan(
            sources=["ofs_nss"],
            providers=[self.uel]
        )

        with (
            patch.object(
                retrieval,
                "plan_question",
                return_value=plan
            ),
            patch.object(
                retrieval,
                "search_documents",
                return_value=[]
            ),
            patch.object(
                retrieval,
                "analyse_nss"
            ) as nss
        ):

            result = self.agent.run(
                "Compare NSS 2024 results for UEL."
            )

        nss.assert_not_called()

        self.assertTrue(
            any(
                "requested NSS year is not supported"
                in warning
                for warning in result["warnings"]
            )
        )

    def test_unsupported_nss_provider_comparison(self):

        plan = self.make_plan(
            sources=["ofs_nss"],
            providers=[self.uel, self.aru]
        )

        with (
            patch.object(
                retrieval,
                "plan_question",
                return_value=plan
            ),
            patch.object(
                retrieval,
                "search_documents",
                return_value=[]
            ),
            patch.object(
                retrieval,
                "analyse_nss"
            ) as nss
        ):

            result = self.agent.run(
                "Compare NSS results for University "
                "of East London and Anglia Ruskin University."
            )

        nss.assert_not_called()

        self.assertTrue(
            any(
                "cannot compare UEL" in warning
                for warning in result["warnings"]
            )
        )

    def test_govuk_missing_url(self):

        plan = self.make_plan(
            sources=["govuk", "institutional"]
        )

        with (
            patch.object(
                retrieval,
                "plan_question",
                return_value=plan
            ),
            patch.object(
                retrieval,
                "search_documents",
                return_value=[]
            ),
            patch.object(
                retrieval,
                "acquire_govuk_policy"
            ) as acquisition
        ):

            result = self.agent.run(
                "What government policy affects universities?"
            )

        acquisition.assert_not_called()

        self.assertTrue(
            any(
                "automatic policy-page discovery"
                in warning
                for warning in result["warnings"]
            )
        )

    def test_missing_hesa_provider(self):

        plan = self.make_plan(
            sources=["hesa"]
        )

        with (
            patch.object(
                retrieval,
                "plan_question",
                return_value=plan
            ),
            patch.object(
                retrieval,
                "search_documents",
                return_value=[]
            ),
            patch.object(
                retrieval,
                "acquire_hesa_provider_dataset"
            ) as acquisition
        ):

            result = self.agent.run(
                "How many students are enrolled?"
            )

        acquisition.assert_not_called()

        self.assertTrue(
            any(
                "No provider count was assumed"
                in warning
                for warning in result["warnings"]
            )
        )

    def test_unverified_provider_blocks_semantic_retrieval(self):

        plan = self.make_plan(
            sources=["ofs_outcomes"],
            providers=[]
        )

        with (
            patch.object(
                retrieval,
                "plan_question",
                return_value=plan
            ),
            patch.object(
                retrieval,
                "search_documents"
            ) as search,
            patch.object(
                retrieval,
                "analyse_ofs_outcomes"
            ) as outcomes
        ):

            result = self.agent.run(
                "What was the official OfS continuation "
                "rate for Northbridge Metropolitan University?"
            )

        search.assert_not_called()
        outcomes.assert_not_called()

        self.assertEqual(result["evidence_count"], 0)

        self.assertTrue(
            any(
                "No verified higher education provider"
                in warning
                for warning in result["warnings"]
            )
        )


    def test_simulated_evidence_excluded_for_real_provider(self):

        plan = self.make_plan(
            sources=["institutional"],
            providers=[self.uel]
        )

        simulated_document = {
            **self.document,
            "source": "institutional_performance.txt",
            "data_type": "simulated",
            "text": "Fictional institutional performance."
        }

        with (
            patch.object(
                retrieval,
                "plan_question",
                return_value=plan
            ),
            patch.object(
                retrieval,
                "search_documents",
                return_value=[
                    self.document,
                    simulated_document
                ]
            )
        ):

            result = self.agent.run(
                "What are the University of East London's "
                "strategic priorities?"
            )

        self.assertEqual(result["evidence_count"], 1)

        self.assertEqual(
            result["evidence"][0]["data_type"],
            "public"
        )


    def test_explicit_mixed_evidence_provenance(self):

        plan = self.make_plan(
            sources=["institutional"],
            providers=[self.uel]
        )

        simulated_document = {
            **self.document,
            "source": "institutional_performance.txt",
            "data_type": "simulated",
            "text": "Fictional institutional performance."
        }

        with (
            patch.object(
                retrieval,
                "plan_question",
                return_value=plan
            ),
            patch.object(
                retrieval,
                "search_documents",
                return_value=[
                    self.document,
                    simulated_document
                ]
            )
        ):

            result = self.agent.run(
                "Compare simulated institutional performance "
                "with the University of East London's "
                "strategic priorities."
            )

        self.assertEqual(result["evidence_count"], 2)

        data_types = [
            item["data_type"]
            for item in result["evidence"]
        ]

        self.assertIn("public", data_types)

        self.assertIn(
            "simulated_institutional_data",
            data_types
        )

        self.assertTrue(
            any(
                "simulated internal institutional data"
                in warning
                for warning in result["warnings"]
            )
        )

        simulated_evidence = next(
            item for item in result["evidence"]
            if item["data_type"] ==
            "simulated_institutional_data"
        )

        self.assertIn(
            "Fictional Example Metropolitan University",
            simulated_evidence["content"]
        )


# ==========================================
# ANALYSIS AGENT TESTS
# ==========================================

class AnalysisAgentTests(unittest.TestCase):

    def setUp(self):

        self.evidence = [
            {
                "source_id": "Source 1",
                "document": "institutional.xlsx",
                "section": "Student Retention",
                "content": "Simulated retention rate: 84%."
            }
        ]

        self.client_patch = patch.object(
            analysis,
            "OpenAI"
        )

        self.mock_openai = self.client_patch.start()
        self.addCleanup(self.client_patch.stop)

        self.agent = analysis.AnalysisAgent(
            model="gpt-4.1-mini"
        )

        self.create = (
            self.mock_openai.return_value
            .responses.create
        )

        self.create.return_value = SimpleNamespace(
            output_text="Evidence-based analysis [Source 1].",
            usage=SimpleNamespace(
                input_tokens=500,
                output_tokens=200
            )
        )

    def test_empty_question(self):

        with self.assertRaisesRegex(
            ValueError,
            "A strategic question is required"
        ):
            self.agent.run("", self.evidence)

        self.create.assert_not_called()

    def test_insufficient_evidence(self):

        result = self.agent.run(
            "Analyse retention.",
            []
        )

        self.assertEqual(
            result["analysis"],
            "Insufficient evidence for analysis."
        )

        self.create.assert_not_called()

    def test_analysis_generation(self):

        result = self.agent.run(
            "Analyse retention.",
            self.evidence
        )

        self.assertEqual(
            result["analysis"],
            "Evidence-based analysis [Source 1]."
        )

        self.assertEqual(
            result["evidence_count"],
            1
        )

        self.assertEqual(
            result["agent"],
            "Analysis & Reasoning Agent"
        )

    def test_analysis_evidence_preservation(self):

        self.agent.run(
            "Analyse retention.",
            self.evidence
        )

        arguments = self.create.call_args.kwargs

        self.assertIn(
            "[Source 1]",
            arguments["input"]
        )

        self.assertIn(
            "institutional.xlsx",
            arguments["input"]
        )

        self.assertIn(
            "Simulated retention rate: 84%.",
            arguments["input"]
        )

        self.assertIn(
            "Never invent institutional statistics",
            arguments["instructions"]
        )

    def test_analysis_model_configuration(self):

        self.agent.run(
            "Analyse retention.",
            self.evidence
        )

        self.create.assert_called_once()

        self.assertEqual(
            self.create.call_args.kwargs["model"],
            "gpt-4.1-mini"
        )

    def test_analysis_token_usage(self):

        result = self.agent.run(
            "Analyse retention.",
            self.evidence
        )

        self.assertEqual(
            result["usage"],
            {
                "input_tokens": 500,
                "output_tokens": 200
            }
        )


# ==========================================
# REPORTING AGENT TESTS
# ==========================================

class ReportingAgentTests(unittest.TestCase):

    def setUp(self):

        self.evidence = [
            {
                "source_id": "Source 1",
                "document": "institutional.xlsx",
                "section": "Student Retention",
                "content": "Simulated retention rate: 84%."
            }
        ]

        self.analysis_text = (
            "Retention requires investigation [Source 1]."
        )

        self.client_patch = patch.object(
            reporting,
            "OpenAI"
        )

        self.mock_openai = self.client_patch.start()
        self.addCleanup(self.client_patch.stop)

        self.agent = reporting.ReportingAgent(
            model="gpt-4.1-mini"
        )

        self.create = (
            self.mock_openai.return_value
            .responses.create
        )

        self.create.return_value = SimpleNamespace(
            output_text=(
                "# Strategic Intelligence Report\n"
                "Evidence-based findings [Source 1]."
            ),
            usage=SimpleNamespace(
                input_tokens=800,
                output_tokens=350
            )
        )

    def test_empty_question(self):

        with self.assertRaisesRegex(
            ValueError,
            "A strategic question is required"
        ):
            self.agent.run(
                "",
                self.analysis_text,
                self.evidence
            )

        self.create.assert_not_called()

    def test_empty_analysis(self):

        with self.assertRaisesRegex(
            ValueError,
            "Analysis is required"
        ):
            self.agent.run(
                "Analyse retention.",
                "",
                self.evidence
            )

        self.create.assert_not_called()

    def test_report_generation(self):

        result = self.agent.run(
            "Analyse retention.",
            self.analysis_text,
            self.evidence
        )

        self.assertIn(
            "# Strategic Intelligence Report",
            result["report"]
        )

        self.assertEqual(
            result["evidence_count"],
            1
        )

        self.assertEqual(
            result["agent"],
            "Reporting Agent"
        )

    def test_analysis_and_evidence_preservation(self):

        self.agent.run(
            "Analyse retention.",
            self.analysis_text,
            self.evidence
        )

        arguments = self.create.call_args.kwargs

        self.assertIn(
            self.analysis_text,
            arguments["input"]
        )

        self.assertIn(
            "institutional.xlsx",
            arguments["input"]
        )

        self.assertIn(
            "Simulated retention rate: 84%.",
            arguments["input"]
        )

        self.assertIn(
            "[Source 1]",
            arguments["input"]
        )

    def test_report_structure_instructions(self):

        self.agent.run(
            "Analyse retention.",
            self.analysis_text,
            self.evidence
        )

        instructions = (
            self.create.call_args.kwargs["instructions"]
        )

        for heading in [
            "Executive Summary",
            "Key Performance Findings",
            "Strategic Risks",
            "Strategic Opportunities",
            "Recommended Actions",
            "Evidence Gaps and Limitations",
            "Sources"
        ]:

            self.assertIn(
                heading,
                instructions
            )

    def test_reporting_token_usage(self):

        result = self.agent.run(
            "Analyse retention.",
            self.analysis_text,
            self.evidence
        )

        self.assertEqual(
            result["usage"],
            {
                "input_tokens": 800,
                "output_tokens": 350
            }
        )


# ==========================================
# ORCHESTRATOR AGENT TESTS
# ==========================================

class OrchestratorAgentTests(unittest.TestCase):

    def setUp(self):

        self.question = "Analyse student retention."

        self.evidence = [
            {
                "source_id": "Source 1",
                "document": "institutional.xlsx",
                "section": "Student Retention",
                "content": "Simulated retention rate: 84%.",
                "data_type": "simulated"
            }
        ]

        self.retrieval = Mock()
        self.analysis = Mock()
        self.reporting = Mock()

        self.retrieval.run.return_value = {
            "evidence": self.evidence
        }

        self.analysis.run.return_value = {
            "analysis": "Evidence-based analysis."
        }

        self.reporting.run.return_value = {
            "report": "Final strategic report."
        }

        with (
            patch.object(
                orchestrator,
                "RetrievalAgent",
                return_value=self.retrieval
            ),
            patch.object(
                orchestrator,
                "AnalysisAgent",
                return_value=self.analysis
            ),
            patch.object(
                orchestrator,
                "ReportingAgent",
                return_value=self.reporting
            )
        ):

            self.agent = orchestrator.OrchestratorAgent()

    def run_workflow(self):

        with redirect_stdout(StringIO()):

            return self.agent.run(
                self.question
            )

    def test_empty_question(self):

        with self.assertRaisesRegex(
            ValueError,
            "A strategic question is required"
        ):
            self.agent.run(" ")

        self.retrieval.run.assert_not_called()

    def test_successful_workflow(self):

        result = self.run_workflow()

        self.assertEqual(
            result["status"],
            "completed"
        )

        self.assertEqual(
            result["report"],
            "Final strategic report."
        )

        self.assertEqual(
            result["analysis"],
            "Evidence-based analysis."
        )

    def test_agent_execution_sequence(self):

        sequence = []

        def retrieve(question):

            sequence.append("retrieval")

            return {
                "evidence": self.evidence
            }

        def analyse(**kwargs):

            sequence.append("analysis")

            return {
                "analysis": "Evidence-based analysis."
            }

        def report(**kwargs):

            sequence.append("reporting")

            return {
                "report": "Final strategic report."
            }

        self.retrieval.run.side_effect = retrieve
        self.analysis.run.side_effect = analyse
        self.reporting.run.side_effect = report

        self.run_workflow()

        self.assertEqual(
            sequence,
            ["retrieval", "analysis", "reporting"]
        )

    def test_agent_communication(self):

        self.run_workflow()

        self.retrieval.run.assert_called_once_with(
            self.question
        )

        self.analysis.run.assert_called_once_with(
            question=self.question,
            evidence=self.evidence
        )

        self.reporting.run.assert_called_once_with(
            question=self.question,
            analysis="Evidence-based analysis.",
            evidence=self.evidence
        )

    def test_evidence_preservation(self):

        result = self.run_workflow()

        self.assertEqual(
            result["evidence"],
            self.evidence
        )

        self.assertEqual(
            result["question"],
            self.question
        )

    def test_execution_log(self):

        result = self.run_workflow()

        self.assertEqual(
            len(result["execution_log"]),
            3
        )

        self.assertEqual(
            [
                item["agent"]
                for item in result["execution_log"]
            ],
            [
                "Retrieval Agent",
                "Analysis & Reasoning Agent",
                "Reporting Agent"
            ]
        )

        self.assertTrue(
            all(
                item["status"] == "completed"
                for item in result["execution_log"]
            )
        )

    def test_insufficient_evidence_workflow(self):

        self.retrieval.run.return_value = {
            "evidence": []
        }

        result = self.run_workflow()

        self.assertEqual(
            result["status"],
            "insufficient_evidence"
        )

        self.assertEqual(
            result["evidence"],
            []
        )

        self.assertEqual(
            len(result["execution_log"]),
            1
        )

        self.analysis.run.assert_not_called()
        self.reporting.run.assert_not_called()

    def test_execution_timing_and_error_propagation(self):

        result = self.run_workflow()

        self.assertIn(
            "total_seconds",
            result
        )

        self.assertGreaterEqual(
            result["total_seconds"],
            0
        )

        self.reporting.run.reset_mock()

        self.analysis.run.side_effect = RuntimeError(
            "Simulated analysis failure"
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "Simulated analysis failure"
        ):
            self.run_workflow()

        self.reporting.run.assert_not_called()

    def test_warnings_preserved_in_completed_workflow(self):

        warnings = [
            "Simulated and public evidence must be distinguished."
        ]

        self.retrieval.run.return_value = {
            "evidence": self.evidence,
            "warnings": warnings
        }

        result = self.run_workflow()

        self.assertEqual(
            result["status"],
            "completed"
        )

        self.assertEqual(
            result["warnings"],
            warnings
        )


    def test_warnings_preserved_in_insufficient_evidence_workflow(self):

        warnings = [
            "No verified provider could be identified."
        ]

        self.retrieval.run.return_value = {
            "evidence": [],
            "warnings": warnings
        }

        result = self.run_workflow()

        self.assertEqual(
            result["status"],
            "insufficient_evidence"
        )

        self.assertEqual(
            result["warnings"],
            warnings
        )

        self.analysis.run.assert_not_called()
        self.reporting.run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
