import logging
import numpy as np
from .models import DrugTarget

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
        
        try:
            with self.driver.session() as session:
                result = session.run(
                    query, 
                    gene=target.gene_symbol, 
                    disease=disease
                )
                record = result.single()
                if record:
                    count = record['evidence_count']
                    
                    if count > 5:
                        return 0.9
                    elif count > 2:
                        return 0.7
                    elif count > 0:
                        return 0.5
        except Exception as e:
            self.logger.error(f"Error checking genetic evidence: {e}")
        
        return 0.0
    
    def _check_expression_evidence(self, target: DrugTarget, disease: str) -> float:
        """Check for expression evidence"""
        # Simplified check - would query expression databases or graph if available
        # For now, we assume if it's in the graph associated with the disease, there's some evidence
        return 0.5 if target.disease_associations else 0.0
    
    def _check_clinical_evidence(self, target: DrugTarget, disease: str) -> float:
        """Check for clinical trial evidence"""
        query = """
        MATCH (df:DataField)
        WHERE toLower(df.raw_value) CONTAINS toLower($gene)
        AND (df.raw_value CONTAINS 'NCT' OR df.raw_value CONTAINS 'clinical trial'
             OR df.raw_value CONTAINS 'phase')
        RETURN count(df) as trial_count
        """
        
        try:
            with self.driver.session() as session:
                result = session.run(query, gene=target.gene_symbol)
                record = result.single()
                if record:
                    count = record['trial_count']
                    
                    if count > 3:
                        return 0.9
                    elif count > 0:
                        return 0.6
        except Exception as e:
            self.logger.error(f"Error checking clinical evidence: {e}")
        
        return 0.0
