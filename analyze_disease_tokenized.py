"""
Analyze disease using tokenized knowledge graph (Neo4j + FAISS) + Web Search + LLM Report
"""

import click
import logging
import os
import json
import faiss
import numpy as np
from neo4j import GraphDatabase
from src.utils.config_loader import ConfigLoader
from src.utils.logger import Logger
from src.rag.embedder import get_model, embed_texts
from src.utils.web_search import WebSearcher
from src.utils.ollama_client import OllamaClient

# Neo4j config
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "password")

class Neo4jRAG:
    def __init__(self):
        self.driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
        self.model, self.device = get_model()
        
        # Load FAISS index and mapping
        try:
            self.index = faiss.read_index("artifacts/word_embeddings.faiss")
            with open("artifacts/word_embeddings_node_id_to_offset.json") as f:
                self.mapping = json.load(f)
                self.id_to_lemma = {v: k for k, v in self.mapping.items()}
        except Exception as e:
            print(f"Warning: Could not load FAISS index: {e}")
            self.index = None

    def close(self):
        self.driver.close()

    def search(self, query, top_k=20):
        print(f"Searching Graph for: {query}")
        
        # 1. Vector Search for similar words
        similar_words = []
        if self.index:
            emb, _ = embed_texts([query], self.model, self.device)
            D, I = self.index.search(emb, top_k)
            
            for idx in I[0]:
                if idx != -1:
                    similar_words.append(self.id_to_lemma[idx])
            print(f"Found similar words: {similar_words}")
        else:
            # Fallback: just use query tokens
            similar_words = query.lower().split()

        # 2. Graph Query
        # Find fields that contain these words
        with self.driver.session() as session:
            result = session.run("""
                MATCH (w:Word)
                WHERE w.lemma IN $words
                MATCH (df:DataField)-[c:CONTAINS_WORD]->(w)
                RETURN df.field_name as field, df.raw_value as value, df.record_id as record_id, sum(c.tfidf) as score
                ORDER BY score DESC
                LIMIT 20
            """, words=similar_words)
            
            records = [r.data() for r in result]
            
        return records

from src.drug_targets import DrugTargetPipeline

@click.command()
@click.option('--disease', required=True, help='Disease to analyze')
@click.option('--query', default=None, help='Specific query for graph search (optional)')
@click.option('--discover-targets', is_flag=True, help='Enable drug target discovery')
@click.option('--config', default='config.json', help='Path to configuration file')
def main(disease, query, discover_targets, config):
    Logger(log_file='analysis.log', level='INFO')
    logger = logging.getLogger(__name__)
    
    config_loader = ConfigLoader(config)
    ollama_config = config_loader.get_ollama_config()
    
    print(f"Analyzing {disease}...")
    
    # 1. Initialize Clients
    rag = Neo4jRAG()
    web_client = WebSearcher()
    ollama = OllamaClient(
        base_url=ollama_config.get('base_url'),
        model=ollama_config.get('model'),
        timeout=ollama_config.get('timeout'),
        num_thread=ollama_config.get('num_thread')
    )
    
    # 2. Graph Search
    if query:
        graph_query = query
    else:
        graph_query = f"treatments and unmet needs for {disease}"
    
    print(f"Using Graph Query: {graph_query}")
    graph_records = rag.search(graph_query)
    
    graph_context = "\n".join([f"- [{r['record_id']}] {r['value']}" for r in graph_records])
    print(f"\nGraph Context ({len(graph_records)} records found)")
    
    # 3. Generate Web Queries
    print("\nGenerating web search queries...")
    queries_text = ollama.generate_search_queries(disease, context=graph_context[:1000]) # Limit context for query gen
    
    import re
    queries = []
    for q in queries_text.split('\n'):
        if q.strip():
            # Remove leading numbers (e.g., "1. ", "2. ") and quotes
            clean_q = re.sub(r'^[\d\.\-\s"]+', '', q.strip()).strip('"')
            if clean_q:
                queries.append(clean_q)
                
    print(f"Queries: {queries}")
    
    # 4. Web Search
    web_results = []
    seen_urls = set()
    
    # Collect all potential URLs first
    all_potential_urls = []
    
    for q in queries:
        print(f"Searching web for: {q}")
        # Search for more URLs to have a buffer
        search_results = web_client.search(q, max_results=10)
        
        for r in search_results:
            url = r.get('url')
            title = r.get('title', '')
            snippet = r.get('body', '')
            
            if url and url not in seen_urls:
                seen_urls.add(url)
                all_potential_urls.append({
                    'url': url,
                    'title': title,
                    'snippet': snippet,
                    'query': q
                })
    
    print(f"Found {len(all_potential_urls)} unique URLs.")
    
    # Sort/Filter URLs using LLM if we have many
    if len(all_potential_urls) > 5:
        print("Ranking URLs for relevance...")
        # We'll batch them to ask LLM
        # Simple heuristic: ask LLM to pick top 10 most relevant to the user query/disease
        
        candidates_str = "\n".join([f"{i}. [{item['title']}]({item['url']}) - {item['snippet'][:100]}..." for i, item in enumerate(all_potential_urls)])
        
        rank_prompt = f"""
        Rank the following search results by relevance to the query: "{query if query else disease}".
        Return the indices (numbers) of the top 15 most relevant URLs, comma-separated.
        
        Results:
        {candidates_str}
        """
        
        try:
            rank_response = ollama.generate(rank_prompt)
            # Extract numbers
            indices = [int(s) for s in re.findall(r'\d+', rank_response)]
            
            # Filter based on indices
            ranked_urls = []
            for idx in indices:
                if 0 <= idx < len(all_potential_urls):
                    ranked_urls.append(all_potential_urls[idx])
            
            # Add any remaining that weren't picked but might be good (up to a limit) if LLM failed to pick enough
            if len(ranked_urls) < 5:
                ranked_urls = all_potential_urls[:15]
                
            all_potential_urls = ranked_urls
            
        except Exception as e:
            print(f"Error ranking URLs: {e}. Using default order.")
            
    # Fetch content until we have enough
    print(f"Attempting to fetch content from top {len(all_potential_urls)} URLs...")
    
    valid_contents = []
    target_count = 5
    
    for item in all_potential_urls:
        if len(valid_contents) >= target_count:
            break
            
        print(f"Fetching: {item['url']}")
        content_obj = web_client.fetch_url_content(item['url'])
        
        if content_obj and content_obj.get('content'):
            # Basic validation: check if content is substantial
            text = content_obj['content']
            if len(text) > 500 and "robot" not in text.lower() and "captcha" not in text.lower():
                valid_contents.append(content_obj)
                print(f"  -> Success ({len(text)} chars)")
            else:
                print("  -> Content too short or invalid")
        else:
            print("  -> Failed to fetch")
            
    web_results = valid_contents
    print(f"Successfully retrieved {len(web_results)} valid web pages.")
        
    web_context = "\n".join([f"- {r.get('title', 'No Title')}: {r.get('content', '')[:300]}... ({r.get('url', '')})" for r in web_results])
    
    # 5. Analyze and Report
    print("\nSynthesizing report...")
    
    # Generate summaries for web content
    web_summaries = []
    if web_results:
        print(f"Summarizing {len(web_results)} web pages...")
        for content in web_results:
            summary = ollama.summarize_url_content(f"{disease} treatments and needs", content)
            if summary['summary'] != 'Rejected content':
                web_summaries.append(summary)
    
    web_context = "\n".join([f"- {r.get('title', 'No Title')}: {r.get('summary', '')} ({r.get('url', '')})" for r in web_summaries])

    # Extract Entities from Graph
    clinical_trials = []
    genes = []
    pathways = []
    diseases = []
    other_entities = []

    # Helper to add unique entities
    seen_ids = set()

    for record in graph_records:
        text = record.get('value', '')
        rec_id = record.get('record_id', '')
        
        if rec_id in seen_ids:
            continue
        seen_ids.add(rec_id)
        
        entity = {'id': rec_id, 'desc': text}
        
        if 'NCT' in rec_id or 'ClinicalTrial' in text:
            # Extract URL if possible, else construct it
            nct_match = re.search(r'NCT\d+', rec_id) or re.search(r'NCT\d+', text)
            if nct_match:
                nct_id = nct_match.group(0)
                clinical_trials.append({
                    'title': text[:100] + "...", 
                    'url': f"https://clinicaltrials.gov/study/{nct_id}",
                    'nct_id': nct_id
                })
        elif 'Gene' in text or 'Protein' in text: 
            genes.append(entity)
        elif 'Pathway' in text:
            pathways.append(entity)
        elif 'Disease' in text and rec_id.lower() != disease.lower():
            diseases.append(entity)
        else:
            other_entities.append(entity)

    # Explicitly fetch clinical trials if none found
    if not clinical_trials:
        print("No clinical trials found in top results. Fetching explicitly...")
        try:
            with rag.driver.session() as session:
                # Look for trials mentioning the disease
                trial_query = """
                MATCH (r:Record)-[:HAS_FIELD]->(df:DataField)
                WHERE r.id STARTS WITH 'trial_' 
                AND toLower(df.raw_value) CONTAINS toLower($disease)
                RETURN r.id as id, df.raw_value as title
                LIMIT 5
                """
                result = session.run(trial_query, disease=disease)
                for record in result:
                    rec_id = record['id']
                    text = record['title']
                    nct_match = re.search(r'NCT\d+', rec_id)
                    if nct_match:
                        nct_id = nct_match.group(0)
                        # Avoid duplicates
                        if not any(t['nct_id'] == nct_id for t in clinical_trials):
                            clinical_trials.append({
                                'title': text[:100] + "...",
                                'url': f"https://clinicaltrials.gov/study/{nct_id}",
                                'nct_id': nct_id
                            })
        except Exception as e:
            print(f"Error fetching clinical trials: {e}")

    # Prepare Data Contexts
    graph_context_str = "\n".join([f"- [{r['record_id']}] {r['value']}" for r in graph_records])
    
    full_context = f"""
    Disease: {disease}
    User Query: {query if query else "General analysis"}
    
    Internal Knowledge Graph Data:
    {graph_context_str}
    
    External Web Search Data:
    {web_context}
    """
    
    # ... (Sections definition remains the same) ...

    # Section-based Generation
    sections = [
        ("Executive Summary", f"Provide a high-level overview of the disease and key findings. IMPORTANT: Specifically address the user's query: '{query if query else 'N/A'}'."),
        ("Disease Mechanism & Unmet Need", "Detail the biological mechanisms, pathophysiology, and current unmet clinical needs."),
        ("Proposed Therapeutic Avenues", f"Discuss potential therapeutic strategies and novel targets. Ensure you address the user's query: '{query if query else 'N/A'}'."),
        ("Feasibility & Risk Assessment", "Evaluate the feasibility of proposed approaches and potential risks or challenges."),
        ("Conclusion", "Summarize the main conclusions and recommend next steps for research.")
    ]

    report_parts = []
    
    # Header
    header = """---
documentclass: article
geometry: margin=2cm, top=1.5cm
header-includes:
  - \\usepackage{graphicx}
  - \\usepackage[absolute,overlay]{textpos}
  - \\usepackage{fancyhdr}
  - \\usepackage{lipsum}
  - \\usepackage{tikz}
  - \\usepackage[export]{adjustbox}
  - \\usepackage{fontspec}
  - \\setmainfont{Noto Serif}
  - \\usepackage{xurl}
  - \\setlength{\\TPHorizModule}{1mm}
  - \\setlength{\\TPVertModule}{1mm}
---

\\pagestyle{empty}

"""
    report_parts.append(header)
    report_parts.append(f"# {disease}: Comprehensive Analysis Report\n\n")

    for section_title, section_instruction in sections:
        print(f"Generating section: {section_title}...")
        prompt = f"""
        You are writing the "{section_title}" section of a scientific report on {disease}.
        
        Context Data:
        {full_context}
        
        Instructions:
        - {section_instruction}
        - Use professional scientific language.
        - Cite specific data points (e.g., [NCT12345], [Web Source 1]).
        - Do NOT include a "References" section in this output (it will be added later).
        - Write only the content for this section.
        """
        
        section_content = ollama.generate(prompt)
        report_parts.append(f"## {section_title}\n\n{section_content}\n\n")

    # Key Entities Section
    print("Generating Key Entities section...")
    report_parts.append("## Key Entities Identified from Knowledge Graph\n\n")
    
    def add_entity_table(title, entities):
        if not entities: return ""
        table = f"### {title}\n\n"
        table += "| ID | Description |\n"
        table += "|---|---|\n"
        for e in entities[:10]: # Limit to 10
            # Clean description - remove newlines and truncate
            desc = e['desc'].replace('\n', ' ').strip()[:100]
            if len(e['desc']) > 100: desc += "..."
            table += f"| {e['id']} | {desc} |\n"
        table += "\n"
        return table

    if genes:
        report_parts.append(add_entity_table("Genes/Proteins", genes))
    if pathways:
        report_parts.append(add_entity_table("Pathways", pathways))
    if diseases:
        report_parts.append(add_entity_table("Related Diseases", diseases))
    if other_entities:
        report_parts.append(add_entity_table("Other Concepts", other_entities))

    # Unified References Section
    print("Generating References section...")
    report_parts.append("## References\n\n")
    
    ref_count = 1
    
    # Web References
    if web_summaries:
        report_parts.append("### Web Resources\n\n")
        for summary in web_summaries:
            report_parts.append(f"{ref_count}. **{summary['title']}**\n")
            report_parts.append(f"   URL: {summary['url']}\n")
            report_parts.append(f"   Summary: {summary['summary']}\n\n")
            ref_count += 1

    # Clinical Trial References
    if clinical_trials:
        report_parts.append("### Clinical Trials (from Knowledge Graph)\n\n")
        for trial in clinical_trials:
            report_parts.append(f"{ref_count}. **{trial['nct_id']}**: {trial['title']}\n")
            report_parts.append(f"   URL: {trial['url']}\n\n")
            ref_count += 1

    final_report = "".join(report_parts)
    
    # Sanitize filename
    safe_disease_name = re.sub(r'[^\w\s-]', '', disease).strip().replace(' ', '_')
    
    # Run Drug Target Discovery if requested
    if discover_targets:
        print("\nRunning Drug Target Discovery Pipeline...")
        target_pipeline = DrugTargetPipeline(rag.driver, ollama, web_client)
        targets = target_pipeline.run(disease)
        
        target_section = target_pipeline.generate_report_section(targets)
        final_report += "\n" + target_section
        
        # Also save targets to JSON
        target_json_file = f"{safe_disease_name}_targets.json"
        with open(target_json_file, 'w') as f:
            json.dump([t.to_dict() for t in targets], f, indent=2)
        print(f"Target data saved to {target_json_file}")
    
    # Save report
    report_file = f"{safe_disease_name}_report.md"
    with open(report_file, 'w') as f:
        f.write(final_report)
        
    print(f"\nReport saved to {report_file}")
    print("-" * 40)
    print(final_report[:500] + "...\n(See file for full report)")
    
    # Generate PDF
    pdf_file = f"{safe_disease_name}_report.pdf"
    print(f"Generating PDF: {pdf_file}...")
    try:
        import subprocess
        subprocess.run(
            ["pandoc", report_file, "-o", pdf_file, "--pdf-engine=xelatex"],
            check=True
        )
        print(f"PDF generated successfully: {pdf_file}")
    except Exception as e:
        print(f"Error generating PDF: {e}")
        print("Ensure pandoc and xelatex are installed.")
    
    rag.close()

if __name__ == '__main__':
    main()
