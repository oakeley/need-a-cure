"""
Unmet need analyzer module
Assesses diseases for unmet clinical needs based on multiple criteria
"""

import pandas as pd
import numpy as np
import logging


logger = logging.getLogger(__name__)


class UnmetNeedAnalyzer:
    """Analyzes diseases to identify unmet clinical needs"""

    def __init__(self, config):
        """
        Initialize unmet need analyzer

        Args:
            config: Configuration dictionary with analysis criteria
        """
        self.config = config
        self.criteria = config.get('unmet_need_criteria', {})

        self.min_daly_score = self.criteria.get('min_daly_score', 1000)
        self.min_prevalence = self.criteria.get('min_prevalence', 0.0001)
        self.max_approved_treatments = self.criteria.get('max_approved_treatments', 1)

        logger.info(f"Initialized UnmetNeedAnalyzer with criteria: DALY>={self.min_daly_score}, prevalence>={self.min_prevalence}, treatments<={self.max_approved_treatments}")

    def assess_disease_burden(self, disease_id, disease_data):
        """
        Assess disease burden using available metrics

        Args:
            disease_id: Disease identifier
            disease_data: DataFrame with disease burden data

        Returns:
            Dictionary with burden metrics
        """
        if disease_data.empty:
            logger.warning(f"No disease data for burden assessment: {disease_id}")
            return {'disease_id': disease_id, 'burden_score': 0}

        disease_row = disease_data[disease_data.get('disease_id', pd.Series()) == disease_id]

        if disease_row.empty:
            logger.debug(f"Disease not found in data: {disease_id}")
            return {'disease_id': disease_id, 'burden_score': 0}

        burden_metrics = {}

        daly_cols = [c for c in disease_data.columns if 'daly' in c.lower()]
        if daly_cols:
            burden_metrics['daly'] = disease_row[daly_cols[0]].values[0]

        mortality_cols = [c for c in disease_data.columns if 'mortality' in c.lower() or 'death' in c.lower()]
        if mortality_cols:
            burden_metrics['mortality'] = disease_row[mortality_cols[0]].values[0]

        prevalence_cols = [c for c in disease_data.columns if 'prevalence' in c.lower()]
        if prevalence_cols:
            burden_metrics['prevalence'] = disease_row[prevalence_cols[0]].values[0]

        incidence_cols = [c for c in disease_data.columns if 'incidence' in c.lower()]
        if incidence_cols:
            burden_metrics['incidence'] = disease_row[incidence_cols[0]].values[0]

        burden_score = self._compute_burden_score(burden_metrics)
        burden_metrics['burden_score'] = burden_score
        burden_metrics['disease_id'] = disease_id

        logger.debug(f"Burden score for {disease_id}: {burden_score:.2f}")
        return burden_metrics

    def _compute_burden_score(self, metrics):
        """
        Compute composite burden score from metrics

        Args:
            metrics: Dictionary of burden metrics

        Returns:
            Normalized burden score
        """
        score = 0.0
        weight_sum = 0.0

        if 'daly' in metrics:
            score += metrics['daly'] * 0.4
            weight_sum += 0.4

        if 'mortality' in metrics:
            score += metrics['mortality'] * 0.3
            weight_sum += 0.3

        if 'prevalence' in metrics:
            score += metrics['prevalence'] * 100000 * 0.2
            weight_sum += 0.2

        if 'incidence' in metrics:
            score += metrics['incidence'] * 100000 * 0.1
            weight_sum += 0.1

        if weight_sum > 0:
            score = score / weight_sum

        return score

    def assess_treatment_availability(self, disease_id, treatment_data, indication_data):
        """
        Assess availability and effectiveness of existing treatments

        Args:
            disease_id: Disease identifier
            treatment_data: DataFrame with treatment information
            indication_data: DataFrame with drug indication data

        Returns:
            Dictionary with treatment availability metrics
        """
        result = {
            'disease_id': disease_id,
            'num_approved_treatments': 0,
            'num_symptomatic_only': 0,
            'num_disease_modifying': 0,
            'has_effective_treatment': False
        }

        if indication_data.empty:
            logger.debug(f"No indication data for {disease_id}")
            return result

        disease_cols = [c for c in indication_data.columns if 'disease' in c.lower() or 'indication' in c.lower()]
        drug_cols = [c for c in indication_data.columns if 'drug' in c.lower() or 'compound' in c.lower()]

        if not disease_cols or not drug_cols:
            logger.warning("Could not identify disease or drug columns in indication data")
            return result

        disease_drugs = indication_data[indication_data[disease_cols[0]] == disease_id]
        result['num_approved_treatments'] = len(disease_drugs)

        if not treatment_data.empty:
            treatment_type_cols = [c for c in treatment_data.columns if 'type' in c.lower() or 'category' in c.lower()]

            if treatment_type_cols:
                for _, drug_row in disease_drugs.iterrows():
                    drug_id = drug_row[drug_cols[0]]
                    drug_treatment = treatment_data[treatment_data.get('drug_id', pd.Series()) == drug_id]

                    if not drug_treatment.empty:
                        treatment_type = str(drug_treatment[treatment_type_cols[0]].values[0]).lower()

                        if 'disease-modifying' in treatment_type or 'curative' in treatment_type:
                            result['num_disease_modifying'] += 1
                        elif 'symptomatic' in treatment_type or 'palliative' in treatment_type:
                            result['num_symptomatic_only'] += 1

        result['has_effective_treatment'] = result['num_disease_modifying'] > 0

        logger.debug(f"Treatment availability for {disease_id}: {result['num_approved_treatments']} approved, {result['num_disease_modifying']} disease-modifying")
        return result

    def classify_unmet_need(self, disease_id, burden_metrics, treatment_metrics):
        """
        Classify level of unmet need for disease

        Args:
            disease_id: Disease identifier
            burden_metrics: Disease burden metrics
            treatment_metrics: Treatment availability metrics

        Returns:
            Dictionary with unmet need classification
        """
        burden_score = burden_metrics.get('burden_score', 0)
        num_treatments = treatment_metrics.get('num_approved_treatments', 0)
        has_effective = treatment_metrics.get('has_effective_treatment', False)

        unmet_need_score = 0.0

        if burden_score >= self.min_daly_score:
            unmet_need_score += 30

        if burden_metrics.get('prevalence', 0) >= self.min_prevalence:
            unmet_need_score += 20

        if num_treatments <= self.max_approved_treatments:
            unmet_need_score += 25

        if not has_effective:
            unmet_need_score += 25

        if num_treatments == 0:
            unmet_need_level = 'CRITICAL'
        elif num_treatments <= self.max_approved_treatments and not has_effective:
            unmet_need_level = 'HIGH'
        elif burden_score >= self.min_daly_score and not has_effective:
            unmet_need_level = 'MODERATE'
        else:
            unmet_need_level = 'LOW'

        result = {
            'disease_id': disease_id,
            'unmet_need_score': unmet_need_score,
            'unmet_need_level': unmet_need_level,
            'burden_score': burden_score,
            'num_treatments': num_treatments,
            'has_effective_treatment': has_effective
        }

        logger.info(f"Unmet need for {disease_id}: {unmet_need_level} (score: {unmet_need_score})")
        return result

    def analyze_all_diseases(self, disease_ids, disease_data, treatment_data, indication_data):
        """
        Analyze unmet needs for all diseases

        Args:
            disease_ids: List of disease identifiers
            disease_data: DataFrame with disease burden data
            treatment_data: DataFrame with treatment information
            indication_data: DataFrame with drug indication data

        Returns:
            DataFrame with unmet need analysis results
        """
        logger.info(f"Analyzing unmet needs for {len(disease_ids)} diseases")

        results = []

        for disease_id in disease_ids:
            burden_metrics = self.assess_disease_burden(disease_id, disease_data)
            treatment_metrics = self.assess_treatment_availability(disease_id, treatment_data, indication_data)
            unmet_need = self.classify_unmet_need(disease_id, burden_metrics, treatment_metrics)

            results.append(unmet_need)

        df = pd.DataFrame(results)
        df = df.sort_values('unmet_need_score', ascending=False)

        logger.info(f"Completed unmet need analysis for {len(df)} diseases")
        return df

    def filter_high_unmet_needs(self, analysis_results, min_level='MODERATE'):
        """
        Filter diseases with high unmet needs

        Args:
            analysis_results: DataFrame with analysis results
            min_level: Minimum unmet need level ('LOW', 'MODERATE', 'HIGH', 'CRITICAL')

        Returns:
            Filtered DataFrame
        """
        level_order = {'LOW': 0, 'MODERATE': 1, 'HIGH': 2, 'CRITICAL': 3}
        min_level_value = level_order.get(min_level, 1)

        filtered = analysis_results[
            analysis_results['unmet_need_level'].map(level_order) >= min_level_value
        ]

        logger.info(f"Filtered to {len(filtered)} diseases with unmet need >= {min_level}")
        return filtered
