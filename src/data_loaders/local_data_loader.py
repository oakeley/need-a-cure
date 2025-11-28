"""
Local data loader module
Loads data from local TSV and HDF5 files
"""

import pandas as pd
import h5py
import os
import json
from pathlib import Path
import logging


logger = logging.getLogger(__name__)


class LocalDataLoader:
    """Loads data from local TSV and HDF5 files"""

    def __init__(self, data_dir="data"):
        """
        Initialize local data loader

        Args:
            data_dir: Root directory containing data files
        """
        self.data_dir = Path(data_dir)
        if not self.data_dir.exists():
            raise FileNotFoundError(f"Data directory not found: {data_dir}")

        logger.info(f"Initialized LocalDataLoader with data_dir: {data_dir}")

    def load_tsv(self, file_path, **kwargs):
        """
        Load TSV file into pandas DataFrame

        Args:
            file_path: Path to TSV file relative to data_dir or absolute path
            **kwargs: Additional arguments passed to pd.read_csv

        Returns:
            pandas DataFrame
        """
        full_path = self._resolve_path(file_path)
        logger.info(f"Loading TSV file: {full_path}")

        df = pd.read_csv(full_path, sep='\t', **kwargs)
        logger.info(f"Loaded {len(df)} rows from {file_path}")

        return df

    def load_hdf5(self, file_path, key=None):
        """
        Load HDF5 file

        Args:
            file_path: Path to HDF5 file relative to data_dir or absolute path
            key: Key for pandas HDF5 store, or None to return file handle

        Returns:
            pandas DataFrame if key provided, otherwise h5py.File handle
        """
        full_path = self._resolve_path(file_path)
        logger.info(f"Loading HDF5 file: {full_path}")

        if key:
            df = pd.read_hdf(full_path, key=key)
            logger.info(f"Loaded dataset '{key}' with {len(df)} rows from {file_path}")
            return df
        else:
            return h5py.File(full_path, 'r')

    def load_all_tsv_files(self, subdirectory=None):
        """
        Load all TSV files from specified subdirectory

        Args:
            subdirectory: Subdirectory within data_dir to search, or None for root

        Returns:
            Dictionary mapping filename to DataFrame
        """
        search_dir = self.data_dir / subdirectory if subdirectory else self.data_dir
        logger.info(f"Loading all TSV files from: {search_dir}")

        tsv_files = list(search_dir.rglob("*.tsv"))
        logger.info(f"Found {len(tsv_files)} TSV files")

        data_dict = {}
        for tsv_file in tsv_files:
            relative_path = tsv_file.relative_to(self.data_dir)
            key = str(relative_path.with_suffix(''))
            data_dict[key] = self.load_tsv(tsv_file)

        return data_dict

    def load_drug_data(self):
        """
        Load drug-related data from databases subdirectory

        Returns:
            Dictionary containing drug datasets
        """
        logger.info("Loading drug-related datasets")

        drug_data = {}
        db_dir = self.data_dir / "imports" / "databases"

        if not db_dir.exists():
            logger.warning(f"Drug database directory not found: {db_dir}")
            return drug_data

        file_mapping = {
            'dgidb_targets': 'dgidb_targets.tsv',
            'drug_side_effects': 'sider_has_side_effect.tsv',
            'drug_indications': 'sider_is_indicated_for.tsv',
            'drug_protein_interactions': 'stitch_drug_acts_on_protein.tsv',
            'drug_disease_associations': 'stitch_associated_with.tsv',
            'cgi_targets': 'cgi_targets.tsv',
            'oncokb_targets': 'oncokb_targets.tsv',
            'drug_publications': 'Drug_Publication_mentioned_in_publication.tsv'
        }

        for key, filename in file_mapping.items():
            file_path = db_dir / filename
            if file_path.exists():
                drug_data[key] = self.load_tsv(file_path.resolve())
                logger.info(f"Loaded {key}: {len(drug_data[key])} records")
            else:
                logger.warning(f"File not found: {filename}")

        return drug_data

    def load_biomarker_data(self):
        """
        Load biomarker data from curated subdirectory

        Returns:
            Dictionary containing biomarker datasets
        """
        logger.info("Loading biomarker datasets")

        biomarker_data = {}
        curated_dir = self.data_dir / "imports" / "curated"

        if not curated_dir.exists():
            logger.warning(f"Curated data directory not found: {curated_dir}")
            return biomarker_data

        file_mapping = {
            'disease_biomarkers': 'protein_is_biomarker_of_disease.tsv',
            'tissue_qc_markers': 'protein_is_qcmarker_in_tissue.tsv'
        }

        for key, filename in file_mapping.items():
            file_path = curated_dir / filename
            if file_path.exists():
                biomarker_data[key] = self.load_tsv(file_path.resolve())
                logger.info(f"Loaded {key}: {len(biomarker_data[key])} records")
            else:
                logger.warning(f"File not found: {filename}")

        return biomarker_data

    def load_hdf5_json_dataset(self, file_path, group_name, dataset_name):
        """
        Load and decode JSON data from HDF5 dataset

        Args:
            file_path: Path to HDF5 file
            group_name: HDF5 group name
            dataset_name: HDF5 dataset name within the group

        Returns:
            Parsed JSON data as list or dict
        """
        full_path = self._resolve_path(file_path)

        with h5py.File(full_path, 'r') as f:
            if group_name not in f:
                logger.warning(f"Group '{group_name}' not found in {file_path}")
                return None

            group = f[group_name]
            if dataset_name not in group:
                logger.warning(f"Dataset '{dataset_name}' not found in group '{group_name}'")
                return None

            dataset = group[dataset_name]

            if dataset.shape == (1,) and dataset.dtype == 'object':
                data_bytes = dataset[0]

                if isinstance(data_bytes, bytes):
                    data_str = data_bytes.decode('utf-8')
                    try:
                        parsed_data = json.loads(data_str)
                        logger.debug(f"Successfully parsed JSON from {dataset_name}")
                        return parsed_data
                    except json.JSONDecodeError as e:
                        logger.error(f"Failed to parse JSON from {dataset_name}: {e}")
                        return None

            logger.warning(f"Unexpected dataset format for {dataset_name}")
            return None

    def load_hdf5_clinical_data(self, file_path):
        """
        Load all clinical data from HDF5 file

        Args:
            file_path: Path to HDF5 clinical dataset file

        Returns:
            Dictionary containing all clinical datasets
        """
        full_path = self._resolve_path(file_path)
        logger.info(f"Loading clinical data from: {full_path}")

        clinical_data = {}
        dataset_names = ['original', 'processed', 'regulated', 'regulation table',
                        'correlation_correlation', 'clinical variables']

        for dataset_name in dataset_names:
            data = self.load_hdf5_json_dataset(file_path, 'clinical', dataset_name)
            if data is not None:
                clinical_data[dataset_name] = data
                logger.info(f"Loaded {dataset_name}: {len(data) if isinstance(data, list) else 'dict'} records")

        return clinical_data

    def load_project_reports(self, project_id=None):
        """
        Load project report data from HDF5 files

        Args:
            project_id: Specific project ID to load, or None for all projects

        Returns:
            Dictionary containing project report data
        """
        logger.info(f"Loading project reports" + (f" for {project_id}" if project_id else ""))

        reports_dir = self.data_dir / "reports"
        if not reports_dir.exists():
            logger.warning(f"Reports directory not found: {reports_dir}")
            return {}

        if project_id:
            project_dirs = [reports_dir / project_id]
        else:
            project_dirs = [d for d in reports_dir.iterdir() if d.is_dir()]

        reports = {}
        for project_dir in project_dirs:
            if not project_dir.exists():
                logger.warning(f"Project directory not found: {project_dir}")
                continue

            project_name = project_dir.name
            reports[project_name] = {}

            for category_dir in project_dir.iterdir():
                if not category_dir.is_dir():
                    continue

                category = category_dir.name
                reports[project_name][category] = {}

                for h5_file in category_dir.glob("*.h5"):
                    dataset_name = h5_file.stem
                    reports[project_name][category][dataset_name] = str(h5_file.resolve())
                    logger.info(f"Found {project_name}/{category}/{dataset_name}")

        return reports

    def load_clinical_trials(self, file_path="trials.json"):
        """
        Load clinical trials data from JSON file

        Args:
            file_path: Path to trials.json file (relative to data_dir or absolute)

        Returns:
            Dictionary containing clinical trials data
        """
        full_path = self._resolve_path(file_path)

        if not full_path.exists():
            full_path = Path(file_path)
            if not full_path.exists():
                logger.warning(f"Clinical trials file not found: {file_path}")
                return None

        logger.info(f"Loading clinical trials from: {full_path}")

        with open(full_path, 'r') as f:
            trials_data = json.load(f)

        metadata = trials_data.get('metadata', {})
        logger.info(f"Loaded clinical trials data: {metadata.get('total_trials', 0)} trials "
                   f"for {metadata.get('total_diseases_with_trials', 0)} diseases")

        return trials_data

    def _resolve_path(self, file_path):
        """
        Resolve file path relative to data directory or as absolute path

        Args:
            file_path: Path to resolve

        Returns:
            Resolved Path object
        """
        path = Path(file_path)

        if path.is_absolute():
            return path
        else:
            return self.data_dir / path

    def load_target_data(self):
        """
        Load external target data (ChEMBL, PDB, UniProt)
        
        Returns:
            Dictionary containing target datasets
        """
        logger.info("Loading external target datasets")
        
        target_data = {}
        # Assuming a 'targets' subdirectory in imports
        target_dir = self.data_dir / "imports" / "targets"
        
        if not target_dir.exists():
            logger.warning(f"Target data directory not found: {target_dir}")
            return target_data
            
        # Map of expected files
        file_mapping = {
            'chembl_bioactivity': 'chembl_bioactivity.tsv',
            'pdb_structures': 'pdb_structures.tsv',
            'uniprot_data': 'uniprot_data.tsv'
        }
        
        for key, filename in file_mapping.items():
            file_path = target_dir / filename
            if file_path.exists():
                target_data[key] = self.load_tsv(file_path.resolve())
                logger.info(f"Loaded {key}: {len(target_data[key])} records")
            else:
                logger.debug(f"Target file not found: {filename}")
                
        return target_data

    def load_opentargets_data(self):
        """
        Load Open Targets data from Parquet files
        
        Returns:
            DataFrame containing merged target data
        """
        logger.info("Loading Open Targets data")
        ot_dir = self.data_dir / "opentargets" / "target"
        
        if not ot_dir.exists():
            logger.warning(f"Open Targets directory not found: {ot_dir}")
            return pd.DataFrame()
            
        try:
            # Load all parquet files in the directory
            files = list(ot_dir.glob("*.parquet"))
            if not files:
                logger.warning(f"No parquet files found in {ot_dir}")
                return pd.DataFrame()
                
            logger.info(f"Found {len(files)} Open Targets parquet files")
            dfs = [pd.read_parquet(f) for f in files]
            combined_df = pd.concat(dfs, ignore_index=True)
            logger.info(f"Loaded Open Targets data: {len(combined_df)} records")
            return combined_df
            
        except Exception as e:
            logger.error(f"Error loading Open Targets data: {e}")
            return pd.DataFrame()

    def load_chembl_data(self):
        """
        Load ChEMBL data from SQLite database
        
        Returns:
            Dictionary of DataFrames (targets, activities)
        """
        logger.info("Loading ChEMBL data")
        chembl_dir = self.data_dir / "chembl"
        
        if not chembl_dir.exists():
            logger.warning(f"ChEMBL directory not found: {chembl_dir}")
            return {}
            
        import sqlite3
        import tarfile
        
        # Check for extracted DB
        db_path = chembl_dir / "chembl_36.db"
        tar_path = chembl_dir / "chembl_36_sqlite.tar.gz"
        
        if not db_path.exists():
            if tar_path.exists():
                logger.info(f"Extracting ChEMBL database from {tar_path}...")
                try:
                    with tarfile.open(tar_path, "r:gz") as tar:
                        # Look for the .db file inside the tar
                        db_member = None
                        for member in tar.getmembers():
                            if member.name.endswith(".db"):
                                db_member = member
                                break
                        
                        if db_member:
                            # Extract only the DB file
                            tar.extract(db_member, path=chembl_dir)
                            # Move it to expected location if nested
                            extracted_path = chembl_dir / db_member.name
                            if extracted_path != db_path:
                                extracted_path.rename(db_path)
                            logger.info("Extraction complete")
                        else:
                            logger.error("No .db file found in ChEMBL archive")
                            return {}
                except Exception as e:
                    logger.error(f"Error extracting ChEMBL DB: {e}")
                    return {}
            else:
                logger.warning("ChEMBL database not found (checked .db and .tar.gz)")
                return {}
        
        # Connect to DB
        try:
            conn = sqlite3.connect(db_path)
            
            # Load targets
            logger.info("Querying ChEMBL targets...")
            targets_query = """
            SELECT t.tid, t.pref_name, t.target_type, t.organism, 
                   td.chembl_id as target_chembl_id
            FROM target_dictionary td
            JOIN target_components tc ON td.tid = tc.tid
            JOIN component_sequences cs ON tc.component_id = cs.component_id
            JOIN targets t ON t.tid = td.tid
            WHERE t.organism = 'Homo sapiens'
            LIMIT 10000
            """
            # Note: Simplified query, adjust schema as needed based on actual ChEMBL schema
            # Actually, let's use a safer query on standard tables
            simple_query = """
            SELECT chembl_id, pref_name, target_type, organism 
            FROM target_dictionary 
            WHERE organism = 'Homo sapiens'
            """
            targets_df = pd.read_sql_query(simple_query, conn)
            
            logger.info(f"Loaded {len(targets_df)} ChEMBL targets")
            
            conn.close()
            return {'targets': targets_df}
            
        except Exception as e:
            logger.error(f"Error querying ChEMBL DB: {e}")
            return {}
