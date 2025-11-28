#!/usr/bin/env python3
"""
Drug Target Discovery Enhancement for Disease Analysis System
Starter implementation file for Claude Code

This file provides the basic structure to integrate drug target discovery
capabilities into the existing analyze_disease_tokenized.py system.
"""

import click
import logging
import os
import json
import numpy as np
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
from enum import Enum
from neo4j import GraphDatabase

# Import existing modules
from src.utils.config_loader import ConfigLoader
from src.utils.logger import Logger
from src.rag.embedder import get_model, embed_texts
from src.utils.web_search import WebSearcher
from src.utils.ollama_client import OllamaClient

# Configuration
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "password")


class TargetTier(Enum):
    """Target prioritization tiers"""
    TIER_1A = "1A"  # Validated with clinical precedent
    TIER_1B = "1B"  # Validated but novel
    TIER_2 = "2"    # Moderate confidence
    TIER_3 = "3"    # Low priority


@dataclass
class DrugTarget:
    """Drug target data structure"""
    target_id: str
    gene_symbol: str
    protein_name: str
    uniprot_id: Optional[str] = None
    druggability_score: float = 0.0
    validation_score: float = 0.0
    tier: Optional[TargetTier] = None
    disease_associations: List[str] = None
    pdb_ids: List[str] = None
    known_drugs: List[str] = None
    
    def to_dict(self) -> Dict:
        return {
            'target_id': self.target_id,
            'gene_symbol': self.gene_symbol,
            'protein_name': self.protein_name,
            'uniprot_id': self.uniprot_id,
            'druggability_score': self.druggability_score,
            'validation_score': self.validation_score,
            'tier': self.tier.value if self.tier else None,
            'disease_associations': self.disease_associations or [],
            'pdb_ids': self.pdb_ids or [],
            'known_drugs': self.known_drugs or []
        }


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
        query = """
        MATCH (df:DataField)
        WHERE toLower(df.raw_value) CONTAINS toLower($disease)
        AND (df.raw_value CONTAINS 'target' OR df.raw_value CONTAINS 'protein' 
             OR df.raw_value CONTAINS 'receptor' OR df.raw_value CONTAINS 'enzyme')
        RETURN df.raw_value as text, df.record_id as source
        LIMIT 50
        """
        
        with self.driver.session() as session:
            result = session.run(query, disease=disease)
            
            for record in result:
                # Extract potential targets from text
                text = record['text']
                extracted_targets = self._extract_targets_from_text(text)
                targets.extend(extracted_targets)
        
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
            results = self.web.search(query, max_results=3)
            
            for result in results:
                if result.get('url'):
                    # Fetch full content
                    content = self.web.fetch_url(result['url'])
                    if content:
                        extracted = self._extract_targets_from_text(
                            content.get('content', '')
                        )
                        targets.extend(extracted)
        
        return targets
    
    def _extract_targets_from_text(self, text: str) -> List[DrugTarget]:
        """Extract target mentions from text using LLM"""
        targets = []
        
        if not text or len(text) < 50:
            return targets
        
        prompt = f"""
        Extract drug target proteins from the following text.
        Return only a JSON list of targets with this structure:
        [
            {{
                "gene_symbol": "GENE",
                "protein_name": "Full protein name",
                "target_class": "receptor/enzyme/channel/etc"
            }}
        ]
        
        Text: {text[:2000]}
        
        Return only valid JSON, no other text.
        """
        
        try:
            response = self.ollama.generate(prompt)
            # Parse JSON response
            if response:
                import re
                # Extract JSON from response
                json_match = re.search(r'\[.*?\]', response, re.DOTALL)
                if json_match:
                    target_list = json.loads(json_match.group())
                    for item in target_list:
                        target = DrugTarget(
                            target_id=f"target_{item.get('gene_symbol', 'unknown')}",
                            gene_symbol=item.get('gene_symbol', ''),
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
        
        return list(all_targets.values())


class DruggabilityAssessor:
    """Assess druggability of identified targets"""
    
    def __init__(self):
        self.logger = logging.getLogger(self.__class__.__name__)
        self.criteria_weights = {
            'structural': 0.30,
            'chemical': 0.25,
            'biological': 0.20,
            'safety': 0.15,
            'precedence': 0.10
        }
    
    def assess_target(self, target: DrugTarget) -> float:
        """
        Assess druggability of a target
        Returns score between 0 and 1
        """
        scores = {}
        
        # Structural druggability
        scores['structural'] = self._assess_structural(target)
        
        # Chemical tractability
        scores['chemical'] = self._assess_chemical(target)
        
        # Biological relevance
        scores['biological'] = self._assess_biological(target)
        
        # Safety profile
        scores['safety'] = self._assess_safety(target)
        
        # Clinical precedence
        scores['precedence'] = self._assess_precedence(target)
        
        # Calculate weighted score
        total_score = sum(
            scores[key] * self.criteria_weights[key]
            for key in scores
        )
        
        target.druggability_score = round(total_score, 3)
        
        self.logger.info(
            f"Target {target.gene_symbol}: druggability={target.druggability_score}"
        )
        
        return target.druggability_score
    
    def _assess_structural(self, target: DrugTarget) -> float:
        """Assess structural druggability"""
        score = 0.5  # Default moderate score
        
        # Check for PDB structures
        if target.pdb_ids:
            score += 0.2
        
        # Check target class
        druggable_classes = ['GPCR', 'kinase', 'protease', 'nuclear receptor']
        if any(tc in str(target.protein_name).lower() for tc in druggable_classes):
            score += 0.3
        
        return min(score, 1.0)
    
    def _assess_chemical(self, target: DrugTarget) -> float:
        """Assess chemical tractability"""
        score = 0.4  # Default
        
        # Check for known drugs
        if target.known_drugs:
            score += 0.4
        
        return score
    
    def _assess_biological(self, target: DrugTarget) -> float:
        """Assess biological relevance"""
        score = 0.5  # Default
        
        # Check disease associations
        if target.disease_associations:
            score += 0.1 * min(len(target.disease_associations), 3)
        
        return min(score, 1.0)
    
    def _assess_safety(self, target: DrugTarget) -> float:
        """Assess safety profile"""
        # Default conservative score
        return 0.6
    
    def _assess_precedence(self, target: DrugTarget) -> float:
        """Assess clinical precedence"""
        score = 0.3
        
        if target.known_drugs:
            score = 0.9
        
        return score


class TargetValidator:
    """Validate targets with evidence"""
    
    def __init__(self, neo4j_driver):
        self.driver = neo4j_driver
        self.logger = logging.getLogger(self.__class__.__name__)
    
    def validate_target(self, target: DrugTarget, disease: str) -> float:
        """
        Validate target with available evidence
        Returns validation score between 0 and 1
        """
        evidence_scores = []
        
        # Check genetic evidence
        genetic_score = self._check_genetic_evidence(target, disease)
        if genetic_score > 0:
            evidence_scores.append(genetic_score)
        
        # Check expression evidence
        expression_score = self._check_expression_evidence(target, disease)
        if expression_score > 0:
            evidence_scores.append(expression_score)
        
        # Check clinical evidence
        clinical_score = self._check_clinical_evidence(target, disease)
        if clinical_score > 0:
            evidence_scores.append(clinical_score)
        
        # Calculate overall validation score
        if evidence_scores:
            target.validation_score = round(np.mean(evidence_scores), 3)
        else:
            target.validation_score = 0.3  # Low default
        
        self.logger.info(
            f"Target {target.gene_symbol}: validation={target.validation_score}"
        )
        
        return target.validation_score
    
    def _check_genetic_evidence(self, target: DrugTarget, disease: str) -> float:
        """Check for genetic validation evidence"""
        # Query knowledge graph for genetic associations
        query = """
        MATCH (df:DataField)
        WHERE toLower(df.raw_value) CONTAINS toLower($gene)
        AND toLower(df.raw_value) CONTAINS toLower($disease)
        AND (df.raw_value CONTAINS 'mutation' OR df.raw_value CONTAINS 'variant'
             OR df.raw_value CONTAINS 'GWAS' OR df.raw_value CONTAINS 'genetic')
        RETURN count(df) as evidence_count
        """
        
        with self.driver.session() as session:
            result = session.run(
                query, 
                gene=target.gene_symbol, 
                disease=disease
            )
            count = result.single()['evidence_count']
            
            if count > 5:
                return 0.9
            elif count > 2:
                return 0.7
            elif count > 0:
                return 0.5
        
        return 0.0
    
    def _check_expression_evidence(self, target: DrugTarget, disease: str) -> float:
        """Check for expression evidence"""
        # Simplified check - would query expression databases
        return 0.5
    
    def _check_clinical_evidence(self, target: DrugTarget, disease: str) -> float:
        """Check for clinical trial evidence"""
        query = """
        MATCH (df:DataField)
        WHERE toLower(df.raw_value) CONTAINS toLower($gene)
        AND (df.raw_value CONTAINS 'NCT' OR df.raw_value CONTAINS 'clinical trial'
             OR df.raw_value CONTAINS 'phase')
        RETURN count(df) as trial_count
        """
        
        with self.driver.session() as session:
            result = session.run(query, gene=target.gene_symbol)
            count = result.single()['trial_count']
            
            if count > 3:
                return 0.9
            elif count > 0:
                return 0.6
        
        return 0.0


class TargetPrioritizer:
    """Prioritize targets using decision tree logic"""
    
    def __init__(self):
        self.logger = logging.getLogger(self.__class__.__name__)
    
    def prioritize_targets(self, targets: List[DrugTarget]) -> List[DrugTarget]:
        """
        Apply decision tree to assign tiers to targets
        """
        for target in targets:
            target.tier = self._assign_tier(target)
            self.logger.info(
                f"Target {target.gene_symbol}: Tier {target.tier.value}"
            )
        
        # Sort by tier and scores
        return sorted(
            targets,
            key=lambda t: (
                self._tier_rank(t.tier),
                -t.druggability_score,
                -t.validation_score
            )
        )
    
    def _assign_tier(self, target: DrugTarget) -> TargetTier:
        """
        Decision tree for tier assignment
        """
        # Check druggability threshold
        if target.druggability_score < 0.6:
            return TargetTier.TIER_3
        
        # Check validation threshold
        if target.validation_score >= 0.7:
            # Check for clinical precedence
            if target.known_drugs:
                return TargetTier.TIER_1A
            else:
                return TargetTier.TIER_1B
        elif target.validation_score >= 0.5:
            return TargetTier.TIER_2
        else:
            return TargetTier.TIER_3
    
    def _tier_rank(self, tier: TargetTier) -> int:
        """Get numeric rank for sorting"""
        ranks = {
            TargetTier.TIER_1A: 0,
            TargetTier.TIER_1B: 1,
            TargetTier.TIER_2: 2,
            TargetTier.TIER_3: 3
        }
        return ranks.get(tier, 99)


def generate_target_report(disease: str, targets: List[DrugTarget]) -> str:
    """
    Generate comprehensive drug target report
    """
    report_parts = []
    
    # Header
    report_parts.append(f"# Drug Target Discovery Report: {disease}\n\n")
    
    # Executive Summary
    report_parts.append("## Executive Summary\n\n")
    
    tier_counts = {}
    for target in targets:
        tier = target.tier.value if target.tier else 'Unassigned'
        tier_counts[tier] = tier_counts.get(tier, 0) + 1
    
    report_parts.append(f"**Total Targets Identified:** {len(targets)}\n\n")
    report_parts.append("**Target Distribution:**\n")
    for tier in ['1A', '1B', '2', '3']:
        count = tier_counts.get(tier, 0)
        report_parts.append(f"- Tier {tier}: {count} targets\n")
    report_parts.append("\n")
    
    # Top targets by tier
    for tier in [TargetTier.TIER_1A, TargetTier.TIER_1B, TargetTier.TIER_2]:
        tier_targets = [t for t in targets if t.tier == tier]
        
        if tier_targets:
            report_parts.append(f"## Tier {tier.value} Targets\n\n")
            
            for target in tier_targets[:5]:  # Top 5 per tier
                report_parts.append(f"### {target.gene_symbol} - {target.protein_name}\n\n")
                report_parts.append(f"**Druggability Score:** {target.druggability_score}/1.0\n")
                report_parts.append(f"**Validation Score:** {target.validation_score}/1.0\n")
                
                if target.pdb_ids:
                    report_parts.append(f"**Available Structures:** {', '.join(target.pdb_ids)}\n")
                
                if target.known_drugs:
                    report_parts.append(f"**Known Drugs:** {', '.join(target.known_drugs)}\n")
                
                report_parts.append("\n")
    
    # Summary table
    report_parts.append("## All Targets Summary\n\n")
    report_parts.append("| Gene | Protein | Tier | Druggability | Validation |\n")
    report_parts.append("|------|---------|------|-------------|------------|\n")
    
    for target in targets[:20]:  # Top 20
        report_parts.append(
            f"| {target.gene_symbol} | "
            f"{target.protein_name[:30]}... | "
            f"{target.tier.value if target.tier else 'N/A'} | "
            f"{target.druggability_score} | "
            f"{target.validation_score} |\n"
        )
    
    return "".join(report_parts)


@click.command()
@click.option('--disease', required=True, help='Disease to analyze')
@click.option('--max-targets', default=50, help='Maximum targets to analyze')
@click.option('--output', default='report.md', help='Output file path')
@click.option('--config', default='config.json', help='Configuration file')
def main(disease, max_targets, output, config):
    """
    Main entry point for drug target discovery
    """
    # Setup logging
    Logger(log_file='target_discovery.log', level='INFO')
    logger = logging.getLogger(__name__)
    
    logger.info(f"Starting drug target discovery for {disease}")
    
    # Load configuration
    config_loader = ConfigLoader(config)
    ollama_config = config_loader.get_ollama_config()
    
    # Initialize components
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    
    ollama = OllamaClient(
        base_url=ollama_config.get('base_url'),
        model=ollama_config.get('model'),
        timeout=ollama_config.get('timeout'),
        num_thread=ollama_config.get('num_thread')
    )
    
    web_searcher = WebSearcher()
    
    # Initialize modules
    identifier = TargetIdentifier(driver, ollama, web_searcher)
    assessor = DruggabilityAssessor()
    validator = TargetValidator(driver)
    prioritizer = TargetPrioritizer()
    
    # 1. Identify targets
    logger.info("Identifying targets...")
    targets = identifier.identify_targets(disease)
    targets = targets[:max_targets]  # Limit for processing
    
    logger.info(f"Processing {len(targets)} targets")
    
    # 2. Assess druggability
    logger.info("Assessing druggability...")
    for target in targets:
        assessor.assess_target(target)
    
    # 3. Validate targets
    logger.info("Validating targets...")
    for target in targets:
        validator.validate_target(target, disease)
    
    # 4. Prioritize targets
    logger.info("Prioritizing targets...")
    prioritized_targets = prioritizer.prioritize_targets(targets)
    
    # 5. Generate report
    logger.info("Generating report...")
    report = generate_target_report(disease, prioritized_targets)
    
    # Save report
    output_file = f"{disease.replace(' ', '_')}_{output}"
    with open(output_file, 'w') as f:
        f.write(report)
    
    logger.info(f"Report saved to {output_file}")
    
    # Save JSON data
    json_file = output_file.replace('.md', '.json')
    with open(json_file, 'w') as f:
        json.dump(
            [t.to_dict() for t in prioritized_targets],
            f,
            indent=2
        )
    
    logger.info(f"Target data saved to {json_file}")
    
    # Print summary
    print(f"\n{'='*60}")
    print(f"Drug Target Discovery Complete for {disease}")
    print(f"{'='*60}")
    print(f"Total targets identified: {len(targets)}")
    
    tier_counts = {}
    for target in prioritized_targets:
        tier = target.tier.value if target.tier else 'Unassigned'
        tier_counts[tier] = tier_counts.get(tier, 0) + 1
    
    print("\nTarget Distribution:")
    for tier in ['1A', '1B', '2', '3']:
        count = tier_counts.get(tier, 0)
        print(f"  Tier {tier}: {count} targets")
    
    if prioritized_targets:
        print(f"\nTop Target: {prioritized_targets[0].gene_symbol}")
        print(f"  Druggability: {prioritized_targets[0].druggability_score}")
        print(f"  Validation: {prioritized_targets[0].validation_score}")
    
    print(f"\nReports saved to:")
    print(f"  - {output_file}")
    print(f"  - {json_file}")
    
    driver.close()


if __name__ == '__main__':
    main()
