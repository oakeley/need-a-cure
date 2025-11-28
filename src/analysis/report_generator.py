"""
Report generation module
Generates scientific reports for clinical feasibility candidates
"""

import logging
import requests
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any
import time
import re
from src.utils.web_search import WebSearcher


logger = logging.getLogger(__name__)


class ReportGenerator:
    """Generates comprehensive reports for therapeutic candidates"""

    def __init__(self, ollama_interface, output_dir="data/reports"):
        """
        Initialize report generator

        Args:
            ollama_interface: OllamaInterface instance for text generation
            output_dir: Directory for report output
        """
        self.ollama = ollama_interface
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.web_client = WebSearcher()

        logger.info(f"Initialized ReportGenerator with output_dir: {output_dir}")

    def generate_candidate_report(self, disease_id, candidate_data, analysis_results, web_summaries=None):
        """
        Generate report for a clinical feasibility candidate

        Args:
            disease_id: Disease identifier
            candidate_data: Dictionary with candidate drug information
            analysis_results: Dictionary with analysis results

        Returns:
            Path to generated report directory
        """
        logger.info(f"Generating report for {disease_id} candidate {candidate_data.get('drug_id', 'Unknown')}")

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_name = f"{disease_id}_{candidate_data.get('drug_id', 'Unknown')}_{timestamp}"
        report_dir = self.output_dir / report_name
        report_dir.mkdir(parents=True, exist_ok=True)

        metadata_file = report_dir / "metadata.txt"
        self._save_metadata(metadata_file, disease_id, candidate_data, analysis_results)
        logger.info(f"Saved metadata to {metadata_file}")

        queries = self._generate_web_queries(disease_id, candidate_data)
        logger.info(f"Generated {len(queries)} web queries")

        self._append_web_query_results(metadata_file, queries)
        logger.info(f"Appended web query results to {metadata_file}")

        return self._generate_markdown_report(report_dir, metadata_file, disease_id, candidate_data, web_summaries)
        logger.info(f"Generated final report: {final_report}")

        return report_dir

    def _save_metadata(self, output_file, disease_id, candidate_data, analysis_results):
        """
        Save candidate metadata to text file

        Args:
            output_file: Path to output file
            disease_id: Disease identifier
            candidate_data: Candidate information
            analysis_results: Analysis results
        """
        with open(output_file, 'w') as f:
            f.write(f"CLINICAL FEASIBILITY CANDIDATE REPORT\n")
            f.write(f"{'=' * 80}\n\n")

            f.write(f"Disease ID: {disease_id}\n")
            f.write(f"Drug/Therapy ID: {candidate_data.get('drug_id', 'N/A')}\n")
            f.write(f"Report Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

            f.write(f"CANDIDATE INFORMATION\n")
            f.write(f"{'-' * 80}\n")
            for key, value in candidate_data.items():
                f.write(f"{key}: {value}\n")
            f.write(f"\n")

            f.write(f"ANALYSIS RESULTS\n")
            f.write(f"{'-' * 80}\n")

            unmet_need = analysis_results.get('unmet_need_analysis', {})
            if unmet_need:
                f.write(f"Unmet Need Level: {unmet_need.get('unmet_need_level', 'N/A')}\n")
                f.write(f"Unmet Need Score: {unmet_need.get('unmet_need_score', 'N/A')}\n\n")

            moa_analysis = analysis_results.get('moa_analysis', {})
            if moa_analysis:
                f.write(f"Mode of Action Analysis:\n")
                targetable_moas = moa_analysis.get('targetable_moas', [])
                if targetable_moas:
                    f.write(f"  Targetable Mechanisms: {len(targetable_moas)}\n")
                    for moa in targetable_moas[:5]:
                        f.write(f"    - {moa}\n")
                f.write(f"\n")

            prioritization = analysis_results.get('prioritization', {})
            if prioritization:
                f.write(f"Prioritization Scores:\n")
                target_based = prioritization.get('target_based', [])
                if target_based:
                    f.write(f"  Target-based Priority Score: {target_based[0].get('priority_score', 'N/A') if target_based else 'N/A'}\n")

                graph_mining = prioritization.get('graph_mining', [])
                if graph_mining:
                    f.write(f"  Knowledge Graph Path Score: {graph_mining[0].get('path_score', 'N/A') if graph_mining else 'N/A'}\n")
                f.write(f"\n")

            recommendations = analysis_results.get('recommendations', [])
            if recommendations:
                f.write(f"RECOMMENDATIONS\n")
                f.write(f"{'-' * 80}\n")
                for i, rec in enumerate(recommendations, 1):
                    f.write(f"{i}. {rec}\n")
                f.write(f"\n")

            disease_targets = analysis_results.get('disease_targets', [])
            if disease_targets:
                f.write(f"DISEASE-ASSOCIATED TARGETS\n")
                f.write(f"{'-' * 80}\n")
                f.write(f"Number of known targets: {len(disease_targets)}\n")
                if disease_targets:
                    f.write(f"Target examples: {', '.join(str(t) for t in disease_targets[:10])}\n")
                f.write(f"\n")

            f.write(f"\nWEB QUERY RESULTS\n")
            f.write(f"{'=' * 80}\n\n")

    def _generate_web_queries(self, disease_id, candidate_data):
        """
        Generate web search queries using Ollama

        Args:
            disease_id: Disease identifier
            candidate_data: Candidate information

        Returns:
            List of web search query strings
        """
        drug_id = candidate_data.get('drug_id', 'Unknown')

        system_prompt = """You are a biomedical researcher preparing to search for scientific literature. Generate specific search queries that would help validate a drug repurposing hypothesis. Each query should be focused and searchable."""

        prompt = f"""Disease: {disease_id}
Candidate Drug: {drug_id}

Generate 5 specific web search queries to research:
1. Clinical evidence for this drug-disease combination
2. Mechanism of action compatibility
3. Safety and pharmacokinetics considerations
4. Similar repurposing attempts
5. Patient population suitability

Format each query on a new line starting with "QUERY:". Make queries concise and searchable."""

        logger.info(f"Generating web queries for {disease_id} - {drug_id}")

        response = self.ollama.generate(prompt, system_prompt=system_prompt)

        queries = []
        for line in response.split('\n'):
            if line.strip().startswith('QUERY:'):
                query = line.replace('QUERY:', '').strip()
                if query:
                    queries.append(query)

        if not queries:
            queries = [
                f"{drug_id} treatment {disease_id}",
                f"{drug_id} mechanism of action {disease_id}",
                f"{drug_id} clinical trial {disease_id}",
                f"{drug_id} safety profile",
                f"{drug_id} drug repurposing"
            ]

        logger.info(f"Generated {len(queries)} queries")
        return queries

    def _search_web(self, query):
        """
        Search web for query results using WebSearcher
        
        Args:
            query: Search query string
            
        Returns:
            Dictionary with search results
        """
        # Clean query
        clean_query = re.sub(r'^[\d\.\-\s"]+', '', query.strip()).strip('"')
        logger.info(f"Searching web for: {clean_query}")
        
        try:
            # Search for URLs
            search_results = self.web_client.search(clean_query, max_results=5)
            
            # Fetch content for top results
            urls = [r['url'] for r in search_results[:3]]
            contents = self.web_client.fetch_multiple_urls(urls, max_urls=3)
            
            return {
                'query': clean_query,
                'status': 'success',
                'url': 'https://duckduckgo.com',
                'results': contents if contents else search_results # Fallback to search results if fetch fails
            }
        except Exception as e:
            logger.error(f"Error searching web: {e}")
            return {'query': clean_query, 'status': 'error', 'results': []}

    def _append_web_query_results(self, metadata_file, queries):
        """
        Execute web queries and append results to metadata file

        Args:
            metadata_file: Path to metadata text file
            queries: List of search queries
        """
        with open(metadata_file, 'a') as f:
            for i, query in enumerate(queries, 1):
                f.write(f"\nQuery {i}: {query}\n")
                f.write(f"{'-' * 80}\n")

                try:
                    search_results = self._search_web(query)

                    if search_results['status'] == 'success':
                        if search_results['results']:
                            f.write(f"Top Results:\n")
                            for j, result in enumerate(search_results['results'], 1):
                                title = result.get('title', 'No title')
                                link = result.get('url', 'No link')
                                snippet = result.get('content', result.get('snippet', ''))[:300] + "..."
                                f.write(f"  {j}. {title}\n     URL: {link}\n     {snippet}\n")
                        else:
                            f.write(f"No results found\n")
                    else:
                        f.write(f"Search failed\n")

                    f.write(f"\n")

                    summary = self._summarize_query_results(query, search_results)
                    f.write(f"Summary:\n{summary}\n\n")

                    time.sleep(2)

                except Exception as e:
                    logger.error(f"Error searching for '{query}': {e}")
                    f.write(f"Error: {str(e)}\n\n")

    def _summarize_query_results(self, query, search_results):
        """
        Use Ollama to summarize search results

        Args:
            query: Original search query
            search_results: Dictionary with search results

        Returns:
            Summary text
        """
        if search_results['status'] != 'success' or not search_results['results']:
            return "No results available to summarize."

        results_text = "\n".join(f"- {r.get('title', '')}: {r.get('content', r.get('snippet', ''))[:500]}" for r in search_results['results'])

        system_prompt = """You are a scientific literature analyst. Provide concise summaries of search results, focusing on key findings and relevance to the research question."""

        prompt = f"""Query: {query}

Search Results:
{results_text}

Provide a brief summary of what these results suggest about the query topic. Focus on scientific relevance and clinical implications. Keep the summary to 2-3 sentences."""

        logger.debug(f"Generating summary for query: {query}")
        summary = self.ollama.generate(prompt, system_prompt=system_prompt)

        return summary.strip()

    def _generate_markdown_report(self, report_dir, metadata_file, disease_id, candidate_data, web_summaries=None):
        """
        Generate final markdown report with LaTeX header

        Args:
            report_dir: Report directory path
            metadata_file: Path to metadata text file
            disease_id: Disease identifier
            candidate_data: Candidate information

        Returns:
            Path to generated markdown file
        """
        logger.info("Generating final markdown report")

        with open(metadata_file, 'r') as f:
            metadata_content = f.read()

        system_prompt = """You are a scientific writer preparing a comprehensive biomedical research report. Create a well-structured markdown document with clear sections: Executive Summary, Disease Background, Therapeutic Candidate Analysis, Evidence Synthesis, Clinical Feasibility Assessment, and Conclusions. Use scientific language and cite specific data points from the provided information."""

        prompt = f"""Create a full scientific breakdown and analysis based on the following data about a potential therapeutic opportunity for {disease_id} using {candidate_data.get('drug_id', 'Unknown')}.

Source Data:
{metadata_content}

Generate a comprehensive scientific report in markdown format. Include:
1. Executive Summary
2. Disease Background and Unmet Need
3. Therapeutic Candidate Overview
4. Mechanism of Action Analysis
5. Evidence from Computational Analysis
6. Literature Evidence Synthesis
7. Clinical Feasibility Assessment
8. Safety and Pharmacokinetic Considerations
9. Conclusions and Recommendations
10. References and Data Sources

Be specific, cite data from the source material, and provide scientific rationale for all assessments."""

        logger.info("Generating scientific breakdown with Ollama")
        report_body = self.ollama.generate(prompt, system_prompt=system_prompt)

        latex_header = """---
documentclass: article
geometry: margin=2cm, top=1.5cm
header-includes:
  - \\usepackage{graphicx}
  - \\usepackage[absolute,overlay]{textpos}
  - \\usepackage{fancyhdr}
  - \\usepackage{lipsum}
  - \\usepackage{tikz}
  - \\usepackage[export]{adjustbox}
  - \\setlength{\\TPHorizModule}{1mm}
  - \\setlength{\\TPVertModule}{1mm}
---

\\pagestyle{empty}

"""

        drug_id = candidate_data.get('drug_id', 'Unknown')
        report_title = f"# Therapeutic Opportunity Analysis: {drug_id} for {disease_id}\n\n"
        report_meta = f"**Report Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
        report_meta += f"**Analysis Type:** Computational Drug Repurposing Analysis\n\n"
        report_meta += f"---\n\n"

        if web_summaries:
            report_body += "\n\n## Detailed References\n\n"
            for i, summary in enumerate(web_summaries, 1):
                report_body += f"{i}. **{summary.get('title', 'No Title')}**\n"
                report_body += f"   URL: {summary.get('url', 'No URL')}\n"
                report_body += f"   Summary: {summary.get('summary', 'No summary available')}\n\n"

        full_report = latex_header + report_title + report_meta + report_body

        output_file = report_dir / "scientific_report.md"
        with open(output_file, 'w') as f:
            f.write(full_report)

        logger.info(f"Saved markdown report to {output_file}")
        return output_file

    def generate_batch_reports(self, disease_id, candidates_list, analysis_results_dict):
        """
        Generate reports for multiple candidates

        Args:
            disease_id: Disease identifier
            candidates_list: List of candidate dictionaries
            analysis_results_dict: Dictionary mapping candidate IDs to analysis results

        Returns:
            List of report directory paths
        """
        logger.info(f"Generating batch reports for {len(candidates_list)} candidates")

        report_dirs = []

        for candidate in candidates_list:
            candidate_id = candidate.get('drug_id')
            analysis_results = analysis_results_dict.get(candidate_id, {})

            report_dir = self.generate_candidate_report(disease_id, candidate, analysis_results)
            report_dirs.append(report_dir)

            time.sleep(5)

        logger.info(f"Generated {len(report_dirs)} reports")
        return report_dirs

    def generate_summary_report(self, disease_id, all_candidates, output_file=None):
        """
        Generate summary report for all candidates of a disease

        Args:
            disease_id: Disease identifier
            all_candidates: List of all candidate dictionaries
            output_file: Optional output file path

        Returns:
            Path to summary report
        """
        logger.info(f"Generating summary report for {disease_id}")

        if output_file is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_file = self.output_dir / f"{disease_id}_summary_{timestamp}.md"

        candidates_text = "\n\n".join([
            f"Candidate {i+1}: {c.get('drug_id', 'Unknown')}\n"
            f"  Priority Score: {c.get('combined_score', c.get('priority_score', 'N/A'))}\n"
            f"  Target: {c.get('target', 'N/A')}\n"
            f"  Evidence: {c.get('evidence_count', 'N/A')}"
            for i, c in enumerate(all_candidates[:10])
        ])

        system_prompt = """You are a pharmaceutical research strategist. Synthesize findings across multiple therapeutic candidates and provide strategic recommendations for research prioritization."""

        prompt = f"""Disease: {disease_id}
Number of Candidates Analyzed: {len(all_candidates)}

Top Candidates:
{candidates_text}

Create a summary report that:
1. Summarizes the overall therapeutic landscape for this disease
2. Highlights the top 3 most promising candidates and rationale
3. Identifies common mechanisms of action across candidates
4. Recommends prioritization strategy for further research
5. Notes any gaps or limitations in the analysis

Format as a concise executive summary in markdown."""

        logger.info("Generating summary with Ollama")
        summary_content = self.ollama.generate(prompt, system_prompt=system_prompt)

        latex_header = """---
documentclass: article
geometry: margin=2cm, top=1.5cm
header-includes:
  - \\usepackage{graphicx}
  - \\usepackage[absolute,overlay]{textpos}
  - \\usepackage{fancyhdr}
  - \\usepackage{lipsum}
  - \\usepackage{tikz}
  - \\usepackage[export]{adjustbox}
  - \\setlength{\\TPHorizModule}{1mm}
  - \\setlength{\\TPVertModule}{1mm}
---

\\pagestyle{empty}

"""

        title = f"# Therapeutic Opportunity Summary: {disease_id}\n\n"
        meta = f"**Report Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
        meta += f"**Candidates Analyzed:** {len(all_candidates)}\n\n"
        meta += f"---\n\n"

        full_summary = latex_header + title + meta + summary_content

        with open(output_file, 'w') as f:
            f.write(full_summary)

        logger.info(f"Saved summary report to {output_file}")
        return output_file
