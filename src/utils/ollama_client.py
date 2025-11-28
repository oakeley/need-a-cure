import requests
import json
import logging
import re
from typing import List, Dict, Any

class OllamaClient:
    """
    Client for interacting with a local Ollama instance.
    """
    def __init__(self, base_url="http://localhost:11434", model="llama3", timeout=120, num_thread=None):
        self.base_url = base_url
        self.model = model
        self.timeout = timeout
        self.num_thread = num_thread
        self.logger = logging.getLogger(__name__)

    def generate(self, prompt, system_prompt=None):
        """
        Generate text using Ollama.
        """
        url = f"{self.base_url}/api/generate"
        
        data = {
            "model": self.model,
            "prompt": prompt,
            "stream": False
        }
        
        if self.num_thread:
            data["options"] = {"num_thread": self.num_thread}
        
        if system_prompt:
            data["system"] = system_prompt

        try:
            self.logger.info(f"Sending request to Ollama (model: {self.model}) with options: {data.get('options', {})}")
            response = requests.post(url, json=data, timeout=self.timeout)
            response.raise_for_status()
            result = response.json()
            return result.get("response", "")
        except requests.exceptions.RequestException as e:
            self.logger.error(f"Error communicating with Ollama: {e}")
            return f"Error: Could not generate response from Ollama. {str(e)}"

    def generate_search_queries(self, disease, context=""):
        """
        Generate search queries for a given disease.
        """
        prompt = f"""
        I am analyzing the disease '{disease}' for unmet clinical needs.
        
        Context: {context}
        
        Generate 3 simple, direct web search queries to find:
        1. Recent clinical trials or failed treatments.
        2. Shared mechanisms of action with other diseases.
        3. New potential therapeutic targets.
        
        CRITICAL INSTRUCTIONS:
        - Output ONLY the queries, one per line.
        - Do NOT number them.
        - Do NOT use quotes around the queries.
        - Do NOT include "Description:" or "Query:".
        - Do NOT include specific years (e.g., "2023").
        - Example format:
          clinical trials for {disease} failures
          {disease} shared mechanisms other diseases
          novel therapeutic targets {disease}
        """
        return self.generate(prompt)

    def analyze_search_results(self, disease, search_results, graph_context=""):
        """
        Analyze search results and provide a summary, incorporating graph context.
        """
        prompt = f"""
        I am analyzing the disease '{disease}'.
        
        Here is context from our internal Knowledge Graph (RAG source):
        {graph_context}
        
        Here are the results from recent web searches:
        {search_results}
        
        Please summarize the key findings. 
        CRITICAL INSTRUCTIONS:
        1. You MUST cross-reference the Web Search results with the Knowledge Graph context.
        2. If the Knowledge Graph context is empty or irrelevant, DO NOT MAKE UP "Internal Data". State that internal data provided no additional insights.
        3. ONLY cite "Insights from Internal Data" if the provided graph context actually contains that information.
        
        Focus on:
        1. Unmet needs (treatment failures, side effects).
        2. Potential mechanisms of action (MoA).
        3. Any drug repurposing candidates.
        
        Keep the summary concise and scientific.
        """
        return self.generate(prompt)

    def create_final_report(self, disease, analysis_data):
        """
        Create a final scientific report in Markdown format.
        """
        system_prompt = "You are a scientific researcher writing a formal report."
        prompt = f"""
        Create a detailed scientific report for '{disease}' based on the following analysis data:
        
        {analysis_data}
        
        Structure the report with these sections:
        1. Executive Summary
        2. Disease Mechanism & Unmet Need
        3. Proposed Therapeutic Avenues (MoA & Repurposing)
        4. Feasibility & Risk Assessment
        5. References (based on the search results provided)
        
        Use professional scientific language. Do NOT include any YAML frontmatter or LaTeX headers in your response, just the markdown content starting with the Executive Summary.
        """
        
        report_body = self.generate(prompt, system_prompt=system_prompt)
        
        # Programmatically prepend the correct LaTeX header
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
        return latex_header + report_body

    def verify_node_relevance(self, query: str, nodes: List[Dict], threshold: float = 0.3) -> List[str]:
        """Use Ollama to verify which nodes are relevant to the query

        Args:
            query: Original user query
            nodes: List of node dicts with 'id', 'name', 'type', 'description'
            threshold: Minimum relevance score (0.0-1.0)

        Returns:
            List of node IDs that are relevant to the query
        """
        if not nodes:
            return []

        try:
            nodes_text = ""
            for i, node in enumerate(nodes):
                node_id = node.get('id', 'unknown')
                node_name = node.get('name', node_id)
                node_type = node.get('type', 'unknown')
                node_desc = node.get('description', node.get('text', ''))

                nodes_text += f"[{i+1}] ID: {node_id}\n"
                nodes_text += f"    Name: {node_name}\n"
                nodes_text += f"    Type: {node_type}\n"
                if node_desc:
                    nodes_text += f"    Info: {node_desc}\n"
                nodes_text += "\n"

            relevance_prompt = f"""You are a biomedical research expert. Evaluate which nodes are relevant to the user's query.

USER QUERY: {query}

NODES TO EVALUATE:
{nodes_text}

TASK: For each node, determine if it is relevant to answering the query.

CRITERIA FOR RELEVANCE:
- Directly related to diseases, genes, compounds, or pathways mentioned in the query
- Connected concepts that help answer the query
- Clinical trials or research relevant to the topic

INSTRUCTIONS:
1. Rate each node from 0.0-1.0 (1.0 = highly relevant, 0.0 = not relevant)
2. Return ONLY nodes with score >= {threshold}
3. Format: [number] score
4. One per line

Example:
[1] 0.9
[3] 0.8
[5] 0.7

Your response:"""

            response = self.generate(relevance_prompt)
            answer = response

            self.logger.debug("Ollama relevance verification response: %s", answer)

            relevant_node_ids = []
            lines = answer.strip().split('\n')

            for line in lines:
                match = (
                    re.match(r'\[(\d+)\]\s*([\d.]+)', line) or
                    re.match(r'(\d+)\s*[:\-]\s*([\d.]+)', line) or
                    re.match(r'(\d+)\s+([\d.]+)', line)
                )

                if match:
                    try:
                        node_num = int(match.group(1))
                        score = float(match.group(2))

                        if score >= threshold and 1 <= node_num <= len(nodes):
                            node = nodes[node_num - 1]
                            relevant_node_ids.append(node.get('id'))
                    except (ValueError, IndexError):
                        continue

            self.logger.info("Verified %d relevant nodes from %d total", len(relevant_node_ids), len(nodes))
            return relevant_node_ids

        except Exception as e:
            self.logger.error("Error verifying node relevance: %s", str(e))
            return [node.get('id') for node in nodes]

    def generate_final_answer(self, user_question: str, web_summaries: List[Dict],
                             graph_data: Dict, node_sources: Dict[str, List[Dict]]) -> Dict:
        """Generate final answer using all collected data

        Args:
            user_question: Original user question
            web_summaries: List of {'url', 'title', 'summary', 'key_facts'}
            graph_data: Graph structure with nodes and links
            node_sources: Dict mapping node_id -> list of source documents

        Returns:
            Dict with 'answer', 'confidence', 'sources', 'attribution'
        """
        # Prepare context from graph
        node_context = []
        for node_id, sources in list(node_sources.items()):
            for source in sources:
                node_context.append(f"[{node_id}]: {source.get('document', '')}")

        node_text = '\n'.join(node_context)

        # Prepare web context with full summaries and key facts
        web_text = ""
        if web_summaries:
            web_parts = []
            for i, summary in enumerate(web_summaries):
                web_parts.append(f"[Web Source {i+1} - {summary.get('title', 'Unknown')}]:")
                web_parts.append(f"Summary: {summary.get('summary', '')}")
                if summary.get('key_facts'):
                    web_parts.append(f"Key findings:")
                    for fact in summary['key_facts']:
                        web_parts.append(f"  - {fact}")
                if summary.get('content'):
                     web_parts.append(f"Content snippet: {summary['content'][:500]}...")
            web_text = '\n'.join(web_parts)

        prompt = f"""You are a biomedical research assistant. Answer the user's question using the provided data sources below.

CRITICAL INSTRUCTIONS:
- Write a clear, human-readable answer in plain English paragraphs
- DO NOT output JSON or structured data formats
- DO NOT include graph_connections, entity lists, or technical metadata
- Cite sources naturally in the text using [node_id] or [Web Source N]
- Write as if explaining to a medical professional
- Focus on answering the question directly and comprehensively

USER QUESTION:
{user_question}

DATABASE SOURCES (Clinical Trials, KEGG, HetioNet):
{node_text}

WEB RESEARCH SOURCES:
{web_text}

GRAPH CONNECTIONS:
The graph contains {len(graph_data.get('nodes', []))} nodes and {len(graph_data.get('links', []))} connections showing relationships between entities.

Provide your answer in this EXACT format (no JSON, no extra decoration):

ANSWER:
[Write your complete answer here in clear paragraphs. Include inline citations like [Web Source 1] or [node_id]. Make it readable and informative.]

CONFIDENCE: [0.0-1.0 score]

SOURCES_USED: [Comma-separated list of sources cited]

ATTRIBUTION:
[For each key claim, show: "Claim" - Source: [Brief quote or reference]]

Respond now with plain text only:"""

        try:
            response = self.generate(prompt)
            result_text = response.strip()

            # Parse the structured response
            answer_match = re.search(r'ANSWER:\s*(.+?)(?=\n\nCONFIDENCE:|$)', result_text, re.DOTALL)
            confidence_match = re.search(r'CONFIDENCE:\s*([\d.]+)', result_text)
            sources_match = re.search(r'SOURCES_USED:\s*(.+?)(?=\n\nATTRIBUTION:|$)', result_text, re.DOTALL)
            attribution_match = re.search(r'ATTRIBUTION:\s*(.+?)$', result_text, re.DOTALL)

            answer = answer_match.group(1).strip() if answer_match else result_text
            confidence = float(confidence_match.group(1)) if confidence_match else 0.5
            sources_used = sources_match.group(1).strip() if sources_match else ""
            attribution = attribution_match.group(1).strip() if attribution_match else ""

            self.logger.info("Generated answer with confidence %s", confidence)

            return {
                'answer': answer,
                'confidence': confidence,
                'sources_used': sources_used,
                'attribution': attribution,
                'raw_response': result_text
            }

        except Exception as e:
            self.logger.error("Error generating final answer: %s", str(e))
            return {
                'answer': "Error generating response. Please try again.",
                'confidence': 0.0,
                'sources_used': "",
                'attribution': "",
                'error': str(e)
            }

    def summarize_url_content(self, query: str, url_content: Dict[str, str]) -> Dict[str, str]:
        """Summarize URL content in the context of the query

        Args:
            query: Original user query
            url_content: Dict with 'url', 'title', 'content'

        Returns:
            Dict with 'url', 'title', 'summary', 'key_facts'
        """
        try:
            summary_prompt = f"""You are a science journalist and Ph.D-level teacher. Make a summary in not more than 500 words of the key information from this web page, emphasize points that are specifically relevant to the user's query. If it is not relevant to the query then reply, without a summary, REJECT.

USER QUERY: {query}

WEB PAGE TITLE: {url_content.get('title', 'No Title')}
WEB PAGE URL: {url_content.get('url', 'No URL')}

WEB PAGE CONTENT:
{url_content.get('content', '')[:10000]}

TASK:
1. Provide a 500 word summary of the key findings relevant to the query
2. Extract specific facts, statistics, or findings that directly address the query
3. List any diseases, genes, drugs, or medical terms mentioned
4. If the information is not relevant to the query respond with REJECT

FORMAT YOUR RESPONSE AS:
SUMMARY: [500 words] or [REJECT]
KEY_FACTS: [Bullet point list] or [REJECT]
ENTITIES: [Comma-separated list of diseases, genes, drugs, pathways] or [REJECT]

Your response:"""

            response = self.generate(summary_prompt)
            answer = response.strip()

            # Parse the response
            summary = ""
            key_facts = []
            entities = []

            if 'REJECT' in answer:
                raise Exception("Content rejected by LLM")

            if 'SUMMARY:' in answer:
                summary_part = answer.split('KEY_FACTS:')[0]
                summary = summary_part.replace('SUMMARY:', '').strip()
            else:
                # Fallback if format is missed but content is there
                summary = answer[:500]

            if 'KEY_FACTS:' in answer:
                facts_part = answer.split('KEY_FACTS:')[1].split('ENTITIES:')[0] if 'ENTITIES:' in answer else answer.split('KEY_FACTS:')[1]
                for line in facts_part.strip().split('\n'):
                    line = line.strip()
                    if line and (line.startswith('-') or line.startswith('*') or line.startswith('•')):
                        key_facts.append(line.lstrip('-*• '))

            if 'ENTITIES:' in answer:
                entities_part = answer.split('ENTITIES:')[1].strip()
                entities = [e.strip() for e in entities_part.split(',') if e.strip()]

            self.logger.info("Summarized content from %s", url_content.get('url', 'unknown'))

            return {
                'url': url_content.get('url', ''),
                'title': url_content.get('title', ''),
                'summary': summary,
                'key_facts': key_facts,
                'entities': entities
            }

        except Exception as e:
            self.logger.error("Rejected URL content or error: %s", str(e))
            return {
                'url': url_content.get('url', ''),
                'title': url_content.get('title', ''),
                'summary': 'Rejected content',
                'key_facts': [],
                'entities': []
            }
