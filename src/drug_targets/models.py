from dataclasses import dataclass, field
from typing import List, Dict, Optional
from enum import Enum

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
    disease_associations: List[str] = field(default_factory=list)
    pdb_ids: List[str] = field(default_factory=list)
    known_drugs: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict:
        return {
            'target_id': self.target_id,
            'gene_symbol': self.gene_symbol,
            'protein_name': self.protein_name,
            'uniprot_id': self.uniprot_id,
            'druggability_score': self.druggability_score,
            'validation_score': self.validation_score,
            'tier': self.tier.value if self.tier else None,
            'disease_associations': self.disease_associations,
            'pdb_ids': self.pdb_ids,
            'known_drugs': self.known_drugs
        }
