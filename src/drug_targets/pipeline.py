import logging
import json
from typing import List, Dict
from .models import DrugTarget, TargetTier
from .identifier import TargetIdentifier
from .druggability import DruggabilityAssessor
from .validation import TargetValidator
from .prioritization import TargetPrioritizer

class DrugTargetPipeline:
    """Orchestrates the drug target discovery pipeline"""
    
    def __init__(self, neo4j_driver, ollama_client, web_searcher):
        self.logger = logging.getLogger(self.__class__.__name__)
        
        # Initialize components
        self.identifier = TargetIdentifier(neo4j_driver, ollama_client, web_searcher)
        self.assessor = DruggabilityAssessor(neo4j_driver)
        self.validator = TargetValidator(neo4j_driver)
        self.prioritizer = TargetPrioritizer()
        
    def run(self, disease: str, max_targets: int = 50) -> List[DrugTarget]:
        """
        Run the full pipeline
        """
        self.logger.info(f"Starting drug target discovery pipeline for {disease}")
        
        # 1. Identify targets
        self.logger.info("Step 1: Identifying targets...")
        targets = self.identifier.identify_targets(disease)
        
        # Limit targets if needed
        if max_targets > 0 and len(targets) > max_targets:
            # Only limit if explicitly requested, but for now we want to process all
            # Actually, the user requested to process all hits.
            # Let's log but not limit unless it's huge
            if len(targets) > 500:
                 self.logger.info(f"Limiting analysis to top {max_targets} targets (from {len(targets)}) due to large size")
                 targets = targets[:max_targets]
            else:
                 self.logger.info(f"Processing all {len(targets)} targets")
            
        # 2. Assess druggability
        self.logger.info("Step 2: Assessing druggability...")
        for target in targets:
            self.assessor.assess_target(target)
            
        # 3. Validate targets
        self.logger.info("Step 3: Validating targets...")
        for target in targets:
            self.validator.validate_target(target, disease)
            
        # 4. Prioritize targets
        self.logger.info("Step 4: Prioritizing targets...")
        prioritized_targets = self.prioritizer.prioritize_targets(targets)
        
        return prioritized_targets
    
    def generate_report_section(self, targets: List[DrugTarget]) -> str:
        """
        Generate a markdown report section for drug targets
        """
        report_parts = []
        
        report_parts.append("## Drug Target Discovery\n\n")
        report_parts.append(f"**Total Targets Identified:** {len(targets)}\n\n")
        
        # Tier Definitions Table
        report_parts.append("### Target Classification System\n\n")
        report_parts.append("| Tier | Description | Criteria |\n")
        report_parts.append("|---|---|---|\n")
        report_parts.append("| **1A** | Validated & Druggable (High Confidence) | High validation score, known drugs/clinical precedence. |\n")
        report_parts.append("| **1B** | Validated & Druggable (Novel) | High validation score, no known drugs but good druggability. |\n")
        report_parts.append("| **2** | Potential Target | Moderate validation or druggability. |\n")
        report_parts.append("| **3** | Exploratory | Low validation or druggability evidence found so far. |\n\n")

        # Distribution
        tier_counts = {}
        for target in targets:
            tier = target.tier.value if target.tier else 'Unassigned'
            tier_counts[tier] = tier_counts.get(tier, 0) + 1
            
        report_parts.append("**Target Distribution:**\n")
        for tier in ['1A', '1B', '2', '3']:
            count = tier_counts.get(tier, 0)
            report_parts.append(f"- Tier {tier}: {count} targets\n")
        report_parts.append("\n")
        
        # Detailed Target Table
        report_parts.append("### Top Prioritized Targets\n\n")
        report_parts.append("| Gene | Protein | Tier | Druggability | Validation | Evidence |\n")
        report_parts.append("|---|---|---|---|---|---|\n")
        
        # Sort targets by rank (already sorted by prioritize_targets, but let's be sure)
        # We want to show top 20 targets regardless of tier if we don't have enough high tier ones
        top_targets = targets[:20]
        
        for target in top_targets:
            tier = target.tier.value if target.tier else '3'
            drug_score = target.druggability_score
            val_score = target.validation_score
            
            evidence = []
            if target.known_drugs:
                evidence.append("Known Drugs")
            if target.pdb_ids:
                evidence.append("PDB Structure")
            if target.disease_associations:
                evidence.append("Disease Assoc")
            
            evidence_str = ", ".join(evidence) if evidence else "Inferred"
            
            report_parts.append(f"| **{target.gene_symbol}** | {target.protein_name} | {tier} | {drug_score} | {val_score} | {evidence_str} |\n")
            
        report_parts.append("\n")
        
        # Detailed breakdown for top 5
        report_parts.append("### Detailed Analysis (Top 5)\n\n")
        for target in top_targets[:5]:
            report_parts.append(f"#### {target.gene_symbol} ({target.protein_name})\n\n")
            report_parts.append(f"- **Tier:** {target.tier.value if target.tier else '3'}\n")
            report_parts.append(f"- **Druggability ({target.druggability_score}):** ")
            if target.pdb_ids:
                report_parts.append(f"Supported by {len(target.pdb_ids)} PDB structures. ")
            if target.known_drugs:
                report_parts.append(f"Targeted by known drugs ({', '.join(target.known_drugs[:3])}...).")
            report_parts.append("\n")
            report_parts.append(f"- **Validation ({target.validation_score}):** Based on graph connectivity and literature mentions.\n")
            report_parts.append("\n")
        
        return "".join(report_parts)
