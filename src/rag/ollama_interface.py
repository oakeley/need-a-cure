"""
Ollama interface module
Provides natural language query interface using local Ollama models
"""

import requests
import json
import logging


logger = logging.getLogger(__name__)


class OllamaInterface:
    """Interface for querying local Ollama models"""

    def __init__(self, base_url="http://localhost:11434", model="llama2", timeout=120):
        """
        Initialize Ollama interface

        Args:
            base_url: Ollama API base URL
            model: Model name to use
            timeout: Request timeout in seconds
        """
        self.base_url = base_url
        self.model = model
        self.timeout = timeout

        logger.info(f"Initialized OllamaInterface with model: {model}")

    def generate(self, prompt, system_prompt=None, stream=False):
        """
        Generate text completion

        Args:
            prompt: User prompt text
            system_prompt: System prompt for context
            stream: Whether to stream response

        Returns:
            Generated text response
        """
        url = f"{self.base_url}/api/generate"

        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": stream
        }

        if system_prompt:
            payload["system"] = system_prompt

        logger.debug(f"Generating with prompt: {prompt[:100]}...")

        response = requests.post(url, json=payload, timeout=self.timeout)
        response.raise_for_status()

        if stream:
            return self._handle_stream(response)
        else:
            result = response.json()
            return result.get('response', '')

    def query_knowledge_graph(self, query, context):
        """
        Query knowledge graph using natural language

        Args:
            query: Natural language query
            context: Knowledge graph context

        Returns:
            Natural language response
        """
        system_prompt = """You are a biomedical knowledge assistant. Answer questions based on the provided context about diseases, drugs, genes, and pathways. Be precise and cite specific relationships when possible."""

        prompt = f"""Context: {context}

Question: {query}

Answer:"""

        logger.info(f"Querying with: {query}")
        return self.generate(prompt, system_prompt=system_prompt)

    def analyze_disease_moa(self, disease_data, drug_data):
        """
        Analyze disease mode of action and drug repurposing opportunities

        Args:
            disease_data: Disease information
            drug_data: Available drug information

        Returns:
            Analysis results
        """
        system_prompt = """You are a pharmaceutical data scientist analyzing drug repurposing opportunities. Identify shared mechanisms of action and potential therapeutic matches."""

        prompt = f"""Disease Information:
{disease_data}

Available Drugs:
{drug_data}

Task: Identify drugs that could be repurposed for this disease based on shared mechanisms of action. Explain the reasoning.

Analysis:"""

        logger.info("Analyzing disease MoA for repurposing")
        return self.generate(prompt, system_prompt=system_prompt)

    def prioritize_therapeutic_avenues(self, disease, candidate_drugs, evidence):
        """
        Prioritize therapeutic avenues based on evidence

        Args:
            disease: Disease name
            candidate_drugs: List of candidate drugs
            evidence: Supporting evidence

        Returns:
            Prioritized recommendations
        """
        system_prompt = """You are a clinical research advisor. Prioritize therapeutic options based on mechanism of action, safety profile, and available evidence."""

        prompt = f"""Disease: {disease}

Candidate Therapies:
{candidate_drugs}

Evidence:
{evidence}

Task: Prioritize these therapeutic avenues and justify your rankings.

Prioritization:"""

        logger.info(f"Prioritizing therapeutic avenues for {disease}")
        return self.generate(prompt, system_prompt=system_prompt)

    def summarize_unmet_needs(self, disease_list, criteria):
        """
        Summarize unmet clinical needs for diseases

        Args:
            disease_list: List of diseases with data
            criteria: Unmet need criteria used

        Returns:
            Summary of unmet needs
        """
        system_prompt = """You are a healthcare policy analyst. Summarize unmet clinical needs and their implications for patients and research priorities."""

        prompt = f"""Diseases Analyzed:
{disease_list}

Unmet Need Criteria:
{criteria}

Task: Summarize the key unmet clinical needs identified and suggest research priorities.

Summary:"""

        logger.info("Summarizing unmet clinical needs")
        return self.generate(prompt, system_prompt=system_prompt)

    def _handle_stream(self, response):
        """
        Handle streaming response

        Args:
            response: Streaming response object

        Returns:
            Complete response text
        """
        full_response = ""

        for line in response.iter_lines():
            if line:
                data = json.loads(line)
                if 'response' in data:
                    full_response += data['response']

        return full_response

    def check_connection(self):
        """
        Check if Ollama service is available

        Returns:
            Boolean indicating if service is reachable
        """
        url = f"{self.base_url}/api/tags"

        response = requests.get(url, timeout=5)
        if response.status_code == 200:
            logger.info("Ollama service is available")
            return True
        else:
            logger.warning("Ollama service not available")
            return False

    def list_models(self):
        """
        List available models

        Returns:
            List of available model names
        """
        url = f"{self.base_url}/api/tags"

        response = requests.get(url, timeout=10)
        response.raise_for_status()

        data = response.json()
        models = [model['name'] for model in data.get('models', [])]

        logger.info(f"Available models: {models}")
        return models
