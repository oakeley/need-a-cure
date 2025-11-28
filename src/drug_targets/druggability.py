import logging
from .models import DrugTarget

class DruggabilityAssessor:
    """Assess druggability of identified targets"""
    
    def __init__(self, neo4j_driver):
        self.driver = neo4j_driver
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
        # Enrich target with data from Neo4j first
        self._enrich_target_data(target)
        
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

    def _enrich_target_data(self, target: DrugTarget):
        """Query Neo4j to find PDB structures, ChEMBL data, etc."""
        if not target.gene_symbol:
            return

        query = """
        MATCH (t:DataField)
        WHERE t.source_id STARTS WITH 'source_target_' 
          AND (toLower(t.raw_value) CONTAINS toLower($gene) OR toLower(t.field_name) CONTAINS toLower($gene))
        RETURN t.source_id as source, t.raw_value as value
        LIMIT 50
        """
        # Note: This is a heuristic search. Ideally we'd have structured nodes.
        # But our ETL creates DataFields.
        # We can look for source_target_pdb_structures and source_target_chembl_bioactivity
        
        try:
            with self.driver.session() as session:
                # Check for PDB
                # Traverse from DataSource -> Record -> DataField
                pdb_query = """
                MATCH (s:DataSource {id: 'source_target_pdb_structures'})-[:HAS_RECORD]->(r:Record)-[:HAS_FIELD]->(df:DataField)
                WHERE df.raw_value CONTAINS $gene
                RETURN count(df) as count
                """
                result = session.run(pdb_query, gene=target.gene_symbol)
                count = result.single()['count']
                if count > 0:
                    target.pdb_ids.append(f"Found {count} structures")

                # Check for ChEMBL
                chembl_query = """
                MATCH (s:DataSource {id: 'source_chembl_targets'})-[:HAS_RECORD]->(r:Record)-[:HAS_FIELD]->(df:DataField)
                WHERE df.raw_value CONTAINS $gene
                RETURN count(df) as count
                """
                result = session.run(chembl_query, gene=target.gene_symbol)
                count = result.single()['count']
                if count > 0:
                    target.known_drugs.append(f"Found in ChEMBL")

        except Exception as e:
            self.logger.error(f"Error enriching target data: {e}")

    
    def _assess_structural(self, target: DrugTarget) -> float:
        """Assess structural druggability"""
        score = 0.5  # Default moderate score
        
        # Check for PDB structures
        if target.pdb_ids:
            score += 0.3
        
        # Check target class (heuristic based on name for now)
        druggable_classes = ['GPCR', 'kinase', 'protease', 'nuclear receptor', 'ion channel']
        if target.protein_name and any(tc.lower() in target.protein_name.lower() for tc in druggable_classes):
            score += 0.2
        
        return min(score, 1.0)
    
    def _assess_chemical(self, target: DrugTarget) -> float:
        """Assess chemical tractability"""
        score = 0.4  # Default
        
        # Check for known drugs
        if target.known_drugs:
            score += 0.4
        
        return min(score, 1.0)
    
    def _assess_biological(self, target: DrugTarget) -> float:
        """Assess biological relevance"""
        score = 0.5  # Default
        
        # Check disease associations
        if target.disease_associations:
            score += 0.1 * min(len(target.disease_associations), 3)
        
        return min(score, 1.0)
    
    def _assess_safety(self, target: DrugTarget) -> float:
        """Assess safety profile"""
        # Default conservative score as we don't have deep safety data yet
        return 0.6
    
    def _assess_precedence(self, target: DrugTarget) -> float:
        """Assess clinical precedence"""
        score = 0.3
        
        if target.known_drugs:
            score = 0.9
        
        return score
