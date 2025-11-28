import logging
from typing import List
from .models import DrugTarget, TargetTier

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
