"""Streamlit interface for HE Strategic Intelligence."""
import logging
import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from agents.orchestrator_agent import OrchestratorAgent

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / '.env', override=True)
st.set_page_config(page_title='HE Strategic Intelligence', page_icon='🎓', layout='wide', initial_sidebar_state='expanded')
css = BASE_DIR / 'styles' / 'style.css'
if css.exists():
    st.markdown(f'<style>{css.read_text(encoding="utf-8")}</style>', unsafe_allow_html=True)

LABELS = {
    'simulated': 'Simulated internal institutional data',
    'simulated_institutional_data': 'Simulated internal institutional data',
    'public': 'Publicly available evidence',
    'official_public_data': 'Official public statistics',
    'official_public_document': 'Official public document',
    'unknown': 'Provenance not specified',
}
SIMULATED = {'simulated', 'simulated_institutional_data'}
EXAMPLES = {
    'Student Retention Strategy': (':material/trending_up:', 'How has undergraduate retention changed across the five schools in the simulated institutional dataset between 2021/22 and 2024/25, and which schools should be prioritised for strategic intervention?'),
    'Student Experience Benchmarking': (':material/query_stats:', "How does the University of East London's performance in the 2026 National Student Survey compare with the UK aggregate for full-time undergraduates? Identify its strongest areas of performance, areas of underperformance and strategic priorities for improving student experience."),
    'Institutional Growth and Planning': (':material/school:', "Using official HESA enrolment data for 2024/25, assess Anglia Ruskin University's student population size. What strategic considerations should senior leadership take into account when planning institutional capacity and resource allocation, and what additional evidence would support these decisions?"),
    'Student Outcomes Comparison': (':material/bar_chart:', 'Using official Office for Students data, compare student continuation rates at the University of East London and Anglia Ruskin University for taught full-time first-degree students in the 2019-2022 reporting cohort. What strategic implications and improvement priorities can be identified from this comparison?'),
    'Policy and Strategic Readiness': (':material/account_balance:', 'What are the strategic opportunities and operational challenges associated with the Lifelong Learning Entitlement, and how should higher education institutions prepare for its implementation using official government guidance at https://www.gov.uk/government/publications/lifelong-learning-entitlement-lle-overview/lifelong-learning-entitlement-overview'),
    'Institutional Strategic Priorities': (':material/track_changes:', "Using the University of East London's 2024/25 annual report, identify its main institutional strategic priorities and recommend performance indicators that senior leadership could use to monitor progress."),
}
SOURCES = [
    ('Internal performance', 'Simulated internal data', 'School-level retention, satisfaction and financial indicators. Dedicated numerical processing currently covers retention; other measures use document retrieval.'),
    ('National Student Survey', 'Official public statistics', '2026 full-time taught-provider workbook. Current numerical adapter covers UEL and the UK aggregate, with supported study-level and question filters.'),
    ('HESA', 'Official public statistics', '2024/25 provider enrolment totals. The adapter supports validated providers and uses a local copy if automatic acquisition is blocked.'),
    ('OfS Student Outcomes', 'Official public statistics', 'Continuation, completion and progression indicators from published provider records, subject to available cohorts and dimensions.'),
    ('GOV.UK', 'Official public documents', 'Government policy retrieved using a supplied official content URL. Automatic policy-page discovery is not implemented.'),
    ('University annual reports', 'Public institutional documents', 'UEL 2023/24 and 2024/25 annual reports, indexed as text passages with PDF page references.'),
]

for key, default in [('strategic_question', ''), ('analysis_result', None), ('submitted_question', ''), ('analysis_error', '')]:
    if key not in st.session_state:
        st.session_state[key] = default


def set_example(question):
    st.session_state.strategic_question = question


def clear_workspace():
    st.session_state.strategic_question = ''
    st.session_state.analysis_result = None
    st.session_state.submitted_question = ''
    st.session_state.analysis_error = ''


def banner():
    st.markdown('''<div class="project-banner"><div class="eyebrow">HIGHER EDUCATION · STRATEGIC DECISION SUPPORT</div><h1>HE Strategic Intelligence</h1><p>Institutional evidence, sector intelligence and AI-assisted analysis.</p></div>''', unsafe_allow_html=True)


def render_results(result):
    st.divider()
    st.header('Analysis results')
    st.caption('Submitted question')
    st.text(st.session_state.submitted_question)
    evidence = result.get('evidence', [])
    log = result.get('execution_log', [])
    worker_names = ['Retrieval Agent', 'Analysis & Reasoning Agent', 'Reporting Agent']
    worker_status = {entry['agent']: entry.get('status', 'unknown') for entry in log}
    complete = sum(worker_status.get(name) == 'completed' for name in worker_names)
    completed = result.get('status') == 'completed'
    if completed:
        st.success('Multi-agent strategic analysis completed. Review the evidence before using recommendations.')
    else:
        st.warning(result.get('report', 'Insufficient supporting evidence.'))
    warnings = list(dict.fromkeys(result.get('warnings') or []))
    if warnings:
        st.subheader('Evidence and data limitations')
        for warning in warnings:
            st.warning(warning)
    if any(item.get('data_type') in SIMULATED for item in evidence):
        st.info('This result contains simulated internal evidence. It does not establish actual performance of a real university.')
    cols = st.columns(3)
    cols[0].metric('Execution time', f"{result.get('total_seconds', 0):.2f} s")
    cols[1].metric('Evidence records', len(evidence))
    cols[2].metric('Agents completed', f'{complete + int(completed)}/4')
    st.caption('Four agents: one coordinating Orchestrator and three processing agents. Completion is not a measure of report accuracy.')
    report_tab, evidence_tab, execution_tab = st.tabs(['Strategic report', 'Supporting evidence', 'Agent execution'])
    with report_tab:
        if completed:
            try:
                from report_export import build_word_report
                word_bytes = build_word_report(result, st.session_state.submitted_question)
                st.download_button(
                    'Download Word report',
                    data=word_bytes,
                    file_name='strategic_intelligence_report.docx',
                    mime='application/vnd.openxmlformats-officedocument.wordprocessingml.document',
                    type='secondary',
                    use_container_width=True,
                )
            except ImportError:
                st.caption('Install python-docx to enable Word export.')
            except Exception:
                logging.exception('Word export failed')
                st.caption('Word export unavailable. Please try again.')
            st.markdown(result.get('report', ''))
        else:
            st.write('No strategic report was generated. Review the limitations above and refine the question.')
    with evidence_tab:
        if not evidence:
            st.caption('No supporting evidence was retrieved.')
        for item in evidence:
            dtype = item.get('data_type', 'unknown')
            with st.expander(f"{item['source_id']} · {item['document']} · {item['section']}"):
                st.write('**Data provenance:**', LABELS.get(dtype, dtype))
                st.write('**Source type:**', item.get('source_type', 'unknown'))
                if dtype in SIMULATED:
                    st.warning('Illustrative internal institutional data; not actual university performance.')
                if item.get('source_url'):
                    st.write('**Source URL:**', item['source_url'])
                st.code(item['content'], language=None)
    with execution_tab:
        st.caption('The Orchestrator coordinates the three processing agents; its status is derived from the returned workflow result.')
        with st.container(border=True):
            st.write('**Orchestrator Agent** — ' + ('Completed' if completed else 'Stopped: insufficient evidence'))
            st.caption('Coordinates evidence retrieval, analysis and reporting.')
        for name in worker_names:
            entry = next((e for e in log if e.get('agent') == name), {})
            with st.container(border=True):
                st.write(f"**{name}** — {entry.get('status', 'not run').capitalize()}")
                if 'evidence_count' in entry:
                    st.caption(f"Evidence records: {entry['evidence_count']}")
        if not completed:
            st.caption('Downstream processing may be skipped when evidence is insufficient.')


def workspace():
    st.header('Strategic Analysis Workspace')
    st.caption('Ask a question about institutional performance, sector statistics or higher education policy.')
    st.info('**Data transparency:** Simulated internal management information is used for research and demonstration. It does not represent actual university performance. External evidence is publicly sourced.')
    st.markdown('**Example questions**')
    cols = st.columns(2)
    for i, (label, (icon, question)) in enumerate(EXAMPLES.items()):
        cols[i % 2].button(label, icon=icon, key=f'example_{i}', on_click=set_example, args=(question,), use_container_width=True)
    question = st.text_area('Your strategic question', key='strategic_question', placeholder='Enter a strategic question or select an example above…', height=140)
    actions = st.columns([3, 1])
    run = actions[0].button('Analyse question', type='primary', use_container_width=True)
    actions[1].button('Clear workspace', on_click=clear_workspace, use_container_width=True)
    if run:
        st.session_state.analysis_result = None
        st.session_state.analysis_error = ''
        st.session_state.submitted_question = question
        if not question.strip():
            st.session_state.analysis_error = 'Please enter a strategic question.'
        elif not os.getenv('OPENAI_API_KEY'):
            st.session_state.analysis_error = 'OpenAI API key not found. Please check your .env file.'
        else:
            try:
                with st.spinner('Retrieving evidence, analysing findings and preparing the report…'):
                    result = OrchestratorAgent(top_k=5, model='gpt-4.1-mini').run(question)
                st.session_state.analysis_result = result
            except Exception:
                logging.exception('Strategic analysis failed')
                st.session_state.analysis_error = 'Unable to complete strategic analysis. Check the terminal for technical details and try again.'
    if st.session_state.analysis_error:
        st.warning(st.session_state.analysis_error)
    if st.session_state.analysis_result is not None:
        if question != st.session_state.submitted_question:
            st.caption('The displayed result is for the previous submitted question. Select Analyse question to run the current text.')
        render_results(st.session_state.analysis_result)


def data_sources():
    st.header('Evidence and Data Sources')
    st.caption('Configured evidence categories and current adapter coverage; availability depends on the local files and acquisition services.')
    cols = st.columns(2)
    for i, (name, provenance, description) in enumerate(SOURCES):
        with cols[i % 2]:
            with st.container(border=True):
                st.subheader(name)
                st.caption(provenance)
                st.write(description)
    st.info('Simulated internal evidence can be combined with public evidence for illustrative strategic scenarios. Actual institutional decisions require authorised internal records and human verification.')


def architecture():
    st.header('System Architecture')
    st.caption('Four agents working together in a coordinated strategic decision-support workflow.')
    st.markdown('**Four-agent workflow**')
    st.caption('Input: strategic question')
    for number, name, description in [
        (1, 'Orchestrator Agent', 'Receives the strategic question, initiates the workflow and coordinates the three processing agents through to the final result.'),
        (2, 'Retrieval Agent', 'Plans evidence requirements, searches ChromaDB and invokes supported deterministic statistical adapters.'),
        (3, 'Analysis & Reasoning Agent', 'Interprets retrieved evidence, identifies findings, risks, opportunities and limitations.'),
        (4, 'Reporting Agent', 'Synthesises the analysis and supporting evidence into a structured strategic report.')]:
        with st.container(border=True):
            st.subheader(f'{number:02d} · {name}')
            st.write(description)
        if number < 4:
            st.markdown('<div style="text-align:center;color:#003054;font-size:22px;line-height:1;" aria-hidden="true">↓</div>', unsafe_allow_html=True)
    st.info('Output: The Orchestrator returns the strategic report, supporting evidence, retrieval warnings and execution details. If evidence is insufficient, it stops the workflow before analysis and reporting.')
    st.caption('The Orchestrator oversees the entire workflow; the remaining three agents execute sequential processing stages. Configuration: GPT-4.1-mini for analysis and reporting; default semantic retrieval depth K = 3.')


def about():
    st.header('About the Project')
    st.subheader('A Multi-Agent AI Framework for Strategic Decision Support in Higher Education: Design, Implementation, and Evaluation')
    st.write('Mina Jafari · MSc Data Science · 2026')
    st.write('**Supervisor:** Dr. Sujit Biswas')
    st.write('This research explores how a multi-agent AI framework can retrieve and synthesise internal institutional and external sector evidence for strategic decision support.')
    st.subheader('Research objectives')

    st.markdown("""
    - **Review:** Critically examine existing AI and strategic decision-support approaches in higher education.
    - **Design:** Develop a multi-agent RAG architecture integrating heterogeneous internal and external evidence sources.
    - **Implement:** Build a functional AI-powered strategic decision-support prototype.
    - **Evaluate:** Assess the framework's effectiveness, performance and limitations through systematic comparative evaluation.
    """)    
    st.subheader('Responsible use')
    st.write('Simulated internal records are used instead of confidential university data. Public sources retain their own provenance. Outputs are decision-support material, not verified institutional decisions; human review and appropriate data governance are required.')


with st.sidebar:
    st.title('HE Strategic Intelligence')
    st.caption('Research Prototype · 2026')
    st.divider()
    st.caption('Workspace')
    pages = {
        'Strategic Analysis': ':material/space_dashboard:',
        'Data Sources': ':material/database:',
        'System Architecture': ':material/account_tree:',
        'About the Project': ':material/info:',
    }
    if st.session_state.get('active_page') not in pages:
        st.session_state.active_page = 'Strategic Analysis'
    for name, icon in pages.items():
        st.button(name, icon=icon, key='nav_' + name,
                  type='primary' if st.session_state.active_page == name else 'secondary',
                  use_container_width=True, on_click=lambda value=name: st.session_state.update(active_page=value))
    page = st.session_state.active_page
    st.divider()
    st.caption('MSc Data Science Dissertation')
    st.write('Mina Jafari')
    st.caption('Supervisor: Dr. Sujit Biswas')

banner()
{'Strategic Analysis': workspace, 'Data Sources': data_sources, 'System Architecture': architecture, 'About the Project': about}[page]()
st.divider()
st.caption('HE Strategic Intelligence · MSc Data Science research prototype · Mina Jafari')
