"""
Integrated analysis module
Combines all analysis components for end-to-end disease analysis and therapeutic prioritization
"""

import logging
import pandas as pd
from .moa_mapper import MoAMapper
from .unmet_need_analyzer import UnmetNeedAnalyzer
from .prioritization_engine import PrioritizationEngine


logger = logging.getLogger(__name__)


class IntegratedAnalysis:
    """Performs integrated analysis combining MoA mapping, unmet need assessment, and prioritization"""

    def __init__(self, knowledge_graph, data_loader, config):
        """
        Initialize integrated analysis

        Args:
            knowledge_graph: KnowledgeGraph instance
            data_loader: LocalDataLoader instance
            config: Configuration dictionary
        """
        self.kg = knowledge_graph
        self.loader = data_loader
        self.config = config

        self.moa_mapper = MoAMapper(knowledge_graph)
        self.need_analyzer = UnmetNeedAnalyzer(config.get_analysis_config())
        self.prioritizer = PrioritizationEngine(knowledge_graph, config.get_analysis_config())

        logger.info("Initialized IntegratedAnalysis")

    def analyze_disease_complete(self, disease_id):
        """
        Perform complete analysis for a disease

        Args:
            disease_id: Disease identifier

        Returns:
            Dictionary with comprehensive analysis results
        """
        logger.info(f"Starting complete analysis for disease: {disease_id}")

        results = {
            'disease_id': disease_id,
            'moa_analysis': {},
            'unmet_need_analysis': {},
            'prioritization': {},
            'recommendations': []
        }

        drug_data = self.loader.load_drug_data()
        biomarker_data = self.loader.load_biomarker_data()

        disease_targets = self.kg.get_neighbors(disease_id)
        results['disease_targets'] = disease_targets

        logger.info("Building MoA map")
        moa_map = self.moa_mapper.build_disease_moa_map(
            pd.DataFrame(),
            pd.DataFrame(),
            pd.DataFrame()
        )

        if disease_id in moa_map:
            results['moa_analysis'] = moa_map[disease_id]

        targetable_moas = self.moa_mapper.identify_targetable_moas(
            {disease_id: results['moa_analysis']},
            drug_data.get('dgidb_targets', pd.DataFrame())
        )
        results['moa_analysis']['targetable_moas'] = targetable_moas.get(disease_id, [])

        logger.info("Assessing unmet need")
        burden_metrics = self.need_analyzer.assess_disease_burden(
            disease_id,
            pd.DataFrame()
        )

        treatment_metrics = self.need_analyzer.assess_treatment_availability(
            disease_id,
            pd.DataFrame(),
            drug_data.get('drug_indications', pd.DataFrame())
        )

        unmet_need = self.need_analyzer.classify_unmet_need(
            disease_id,
            burden_metrics,
            treatment_metrics
        )
        results['unmet_need_analysis'] = unmet_need

        logger.info("Prioritizing therapeutic avenues")

        target_results = self.prioritizer.target_based_repositioning(
            disease_id,
            disease_targets,
            drug_data.get('dgidb_targets', pd.DataFrame())
        )
        results['prioritization']['target_based'] = target_results.to_dict('records') if not target_results.empty else []

        graph_results = self.prioritizer.knowledge_graph_mining(disease_id)
        results['prioritization']['graph_mining'] = graph_results[:10]

        logger.info("Generating recommendations")
        recommendations = self._generate_recommendations(results)
        results['recommendations'] = recommendations

        logger.info(f"Completed analysis for {disease_id}")
        return results

    def analyze_multiple_diseases(self, disease_ids, min_unmet_level='MODERATE'):
        """
        Analyze multiple diseases and identify those with unmet needs

        Args:
            disease_ids: List of disease identifiers
            min_unmet_level: Minimum unmet need level to include

        Returns:
            DataFrame with analysis results for all diseases
        """
        logger.info(f"Analyzing {len(disease_ids)} diseases")

        drug_data = self.loader.load_drug_data()
        indication_data = drug_data.get('drug_indications', pd.DataFrame())

        results = []

        for disease_id in disease_ids:
            burden_metrics = self.need_analyzer.assess_disease_burden(
                disease_id,
                pd.DataFrame()
            )

            treatment_metrics = self.need_analyzer.assess_treatment_availability(
                disease_id,
                pd.DataFrame(),
                indication_data
            )

            unmet_need = self.need_analyzer.classify_unmet_need(
                disease_id,
                burden_metrics,
                treatment_metrics
            )

            disease_targets = self.kg.get_neighbors(disease_id)
            num_targets = len(disease_targets)

            unmet_need['num_known_targets'] = num_targets
            results.append(unmet_need)

        df = pd.DataFrame(results)

        filtered_df = self.need_analyzer.filter_high_unmet_needs(df, min_level=min_unmet_level)

        logger.info(f"Found {len(filtered_df)} diseases with unmet need >= {min_unmet_level}")
        return filtered_df

    def identify_repurposing_opportunities(self, disease_id):
        """
        Identify drug repurposing opportunities for a disease

        Args:
            disease_id: Disease identifier

        Returns:
            DataFrame with ranked repurposing opportunities
        """
        logger.info(f"Identifying repurposing opportunities for {disease_id}")

        drug_data = self.loader.load_drug_data()
        disease_targets = self.kg.get_neighbors(disease_id)

        target_results = self.prioritizer.target_based_repositioning(
            disease_id,
            disease_targets,
            drug_data.get('dgidb_targets', pd.DataFrame())
        )

        graph_results = self.prioritizer.knowledge_graph_mining(disease_id)

        combined_results = self.prioritizer.combine_evidence(
            pd.DataFrame(),
            target_results,
            graph_results
        )

        logger.info(f"Found {len(combined_results)} repurposing opportunities")
        return combined_results

    def find_shared_moa_opportunities(self, min_diseases=2):
        """
        Find diseases sharing modes of action for multi-indication drug development

        Args:
            min_diseases: Minimum number of diseases sharing MoA

        Returns:
            Dictionary with shared MoA analysis
        """
        logger.info("Finding shared MoA opportunities")

        disease_nodes = self.kg.find_nodes_by_type('Disease')

        moa_map = self.moa_mapper.build_disease_moa_map(
            pd.DataFrame(),
            pd.DataFrame(),
            pd.DataFrame()
        )

        shared_moas = self.moa_mapper.find_shared_moas(moa_map, min_diseases=min_diseases)

        logger.info(f"Found {shared_moas['num_shared_pathways']} shared pathways")
        return shared_moas

    def _generate_recommendations(self, analysis_results):
        """
        Generate therapeutic recommendations based on analysis results

        Args:
            analysis_results: Dictionary with analysis results

        Returns:
            List of recommendation strings
        """
        recommendations = []

        unmet_need = analysis_results.get('unmet_need_analysis', {})
        unmet_level = unmet_need.get('unmet_need_level', 'LOW')

        if unmet_level in ['HIGH', 'CRITICAL']:
            recommendations.append(f"HIGH PRIORITY: Disease has {unmet_level} unmet need")

        target_based = analysis_results.get('prioritization', {}).get('target_based', [])
        if target_based:
            top_drug = target_based[0].get('drug_id', 'Unknown')
            recommendations.append(f"Target-based analysis identifies {top_drug} as repurposing candidate")

        graph_mining = analysis_results.get('prioritization', {}).get('graph_mining', [])
        if graph_mining:
            top_path = graph_mining[0]
            recommendations.append(f"Knowledge graph identifies connection via {len(top_path.get('path', []))-1} intermediate nodes")

        targetable_moas = analysis_results.get('moa_analysis', {}).get('targetable_moas', [])
        if targetable_moas:
            recommendations.append(f"Found {len(targetable_moas)} targetable mechanisms with existing drugs")

        if not recommendations:
            recommendations.append("Further investigation needed - limited data available")

        return recommendations

    def export_results(self, results, output_path):
        """
        Export analysis results to file

        Args:
            results: Analysis results dictionary or DataFrame
            output_path: Path to output file
        """
        logger.info(f"Exporting results to {output_path}")

        if isinstance(results, pd.DataFrame):
            results.to_csv(output_path, index=False)
        elif isinstance(results, dict):
            import json
            with open(output_path, 'w') as f:
                json.dump(results, f, indent=2, default=str)
        else:
            logger.error(f"Unsupported results type: {type(results)}")
            return

        logger.info(f"Results exported to {output_path}")
