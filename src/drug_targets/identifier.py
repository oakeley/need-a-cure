import logging
import json
import re
from typing import List, Dict
from .models import DrugTarget

class TargetIdentifier:
    """Identifies potential drug targets for a disease"""
    
    def __init__(self, neo4j_driver, ollama_client, web_searcher):
        self.driver = neo4j_driver
        self.ollama = ollama_client
        self.web = web_searcher
        self.logger = logging.getLogger(self.__class__.__name__)
    
    def identify_targets(self, disease: str) -> List[DrugTarget]:
        """
        Main method to identify drug targets for a disease
        """
        self.logger.info(f"Identifying targets for {disease}")
        
        # 1. Query internal knowledge graph
        kg_targets = self._query_knowledge_graph(disease)
        self.logger.info(f"Found {len(kg_targets)} targets in knowledge graph")
        
        # 2. Search web for additional targets
        web_targets = self._search_web_targets(disease)
        self.logger.info(f"Found {len(web_targets)} targets from web search")
        
        # 3. Merge and deduplicate
        all_targets = self._merge_targets(kg_targets, web_targets)
        self.logger.info(f"Total unique targets: {len(all_targets)}")
        
        return all_targets
    
    def _query_knowledge_graph(self, disease: str) -> List[DrugTarget]:
        """Query Neo4j for disease-associated targets"""
        targets = []
        
        # First, try to find existing drug targets
        # We look for DataFields that mention 'target' or 'protein' in context of the disease
        # or specific relationships if we had them. For now, text search on DataFields.
        query = """
        MATCH (df:DataField)
        WHERE toLower(df.raw_value) CONTAINS toLower($disease)
        AND (df.raw_value CONTAINS 'target' OR df.raw_value CONTAINS 'protein' 
             OR df.raw_value CONTAINS 'receptor' OR df.raw_value CONTAINS 'enzyme')
        RETURN df.raw_value as text, df.record_id as source
        LIMIT 50
        """
        
        try:
            with self.driver.session() as session:
                result = session.run(query, disease=disease)
                
                for record in result:
                    # Extract potential targets from text
                    text = record['text']
                    extracted_targets = self._extract_targets_from_text(text)
                    targets.extend(extracted_targets)
        except Exception as e:
            self.logger.error(f"Error querying knowledge graph: {e}")
        
        return targets
    
    def _search_web_targets(self, disease: str) -> List[DrugTarget]:
        """Search web for drug targets"""
        targets = []
        
        # Generate target-specific queries
        queries = [
            f"{disease} drug targets validated",
            f"{disease} therapeutic targets clinical trials",
            f"{disease} druggable proteins",
            f"{disease} target identification genomics"
        ]
        
        for query in queries:
            self.logger.info(f"Web searching: {query}")
            try:
                results = self.web.search(query, max_results=3)
                
                urls = [r['url'] for r in results if r.get('url')]
                if urls:
                    contents = self.web.fetch_multiple_urls(urls, max_urls=2)
                    for content in contents:
                        extracted = self._extract_targets_from_text(
                            content.get('content', '')[:5000] # Limit content length
                        )
                        targets.extend(extracted)
            except Exception as e:
                self.logger.error(f"Error searching web for {query}: {e}")
        
        return targets
    
    def _extract_targets_from_text(self, text: str) -> List[DrugTarget]:
        """Extract target mentions from text using LLM"""
        targets = []
        
        if not text or len(text) < 50:
            return targets
        
        prompt = f"""
        Extract drug target proteins from the following text.
        Return ONLY a JSON list of objects. Do not include any explanation or markdown formatting.
        Use DOUBLE QUOTES for all keys and values.
        
        IMPORTANT: For "gene_symbol", use the official Gene Symbol (e.g., "EGFR", "TP53"), NOT the Entrez ID or Ensembl ID.
        
        Example format:
        [
            {{
                "gene_symbol": "EGFR",
                "protein_name": "Epidermal growth factor receptor",
                "target_class": "receptor"
            }}
        ]
        
        Text: {text[:2000]}
        """
        
        try:
            response = self.ollama.generate(prompt)
            # Parse JSON response
            if response:
                # Clean response
                # Remove markdown code blocks if present
                clean_response = re.sub(r'```json\s*|\s*```', '', response)
                
                # Extract JSON list - find first [ and last ]
                start_idx = clean_response.find('[')
                end_idx = clean_response.rfind(']')
                
                if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
                    json_str = clean_response[start_idx:end_idx+1]
                    target_list = []
                    
                    try:
                        target_list = json.loads(json_str)
                    except json.JSONDecodeError:
                        # Try to fix common issues
                        # 1. Fallback to ast.literal_eval for single-quoted JSON
                        try:
                            import ast
                            target_list = ast.literal_eval(json_str)
                        except:
                            # 2. Last resort: Regex extraction
                            self.logger.warning(f"JSON parsing failed, attempting regex extraction...")
                            target_list = []
                            
                            object_matches = re.finditer(r'\{[^{}]+\}', json_str)
                            for match in object_matches:
                                obj_str = match.group()
                                # Extract gene_symbol
                                gene_match = re.search(r'[\'"]gene_symbol[\'"]\s*:\s*[\'"]([^"\']+)[\'"]', obj_str)
                                protein_match = re.search(r'[\'"]protein_name[\'"]\s*:\s*[\'"]([^"\']+)[\'"]', obj_str)
                                
                                if gene_match:
                                    target_list.append({
                                        'gene_symbol': gene_match.group(1),
                                        'protein_name': protein_match.group(1) if protein_match else ''
                                    })

                    if isinstance(target_list, list):
                        for item in target_list:
                            if not isinstance(item, dict): continue
                            gene = item.get('gene_symbol', '')
                            # Skip if gene looks like an ID (all digits)
                            if gene and str(gene).isdigit():
                                continue
                                
                            if gene:
                                gene = str(gene).upper()
                                if len(gene) < 15: # Basic validation
                                    target = DrugTarget(
                                        target_id=f"target_{gene}",
                                        gene_symbol=gene,
                                        protein_name=item.get('protein_name', '')
                                    )
                                    targets.append(target)
        except Exception as e:
            self.logger.error(f"Error extracting targets: {e}")
        
        return targets
    
    def _merge_targets(self, kg_targets: List[DrugTarget], 
                      web_targets: List[DrugTarget]) -> List[DrugTarget]:
        """Merge and deduplicate targets"""
        all_targets = {}
        
        for target in kg_targets + web_targets:
            key = target.gene_symbol.upper()
            if key and key not in all_targets:
                all_targets[key] = target
            elif key in all_targets:
                # Merge info if needed (e.g. combine protein names if one is better)
                existing = all_targets[key]
                if len(target.protein_name) > len(existing.protein_name):
                    existing.protein_name = target.protein_name
        
        return list(all_targets.values())
