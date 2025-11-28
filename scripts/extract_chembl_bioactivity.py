import sqlite3
import pandas as pd
import os
import logging
from pathlib import Path

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def extract_chembl_bioactivity(data_dir="data"):
    """
    Extract bioactivity data from ChEMBL SQLite database to TSV
    """
    data_path = Path(data_dir)
    chembl_dir = data_path / "chembl"
    output_dir = data_path / "imports" / "targets"
    output_file = output_dir / "chembl_bioactivity.tsv"
    
    # Find DB file
    db_path = chembl_dir / "chembl_36.db"
    if not db_path.exists():
        logger.error(f"ChEMBL database not found at {db_path}")
        return
        
    logger.info(f"Connecting to ChEMBL database: {db_path}")
    
    try:
        conn = sqlite3.connect(db_path)
        
        # Query for bioactivity data (IC50, Ki, Kd for human targets)
        # Limit to 100,000 records to keep file size manageable for this demo
        query = """
        SELECT 
            td.chembl_id as target_chembl_id,
            md.chembl_id as molecule_chembl_id,
            act.standard_type,
            act.standard_value,
            act.standard_units,
            act.pchembl_value
        FROM activities act
        JOIN assays ass ON act.assay_id = ass.assay_id
        JOIN target_dictionary td ON ass.tid = td.tid
        JOIN molecule_dictionary md ON act.molregno = md.molregno
        WHERE td.organism = 'Homo sapiens'
          AND act.standard_type IN ('IC50', 'Ki', 'Kd', 'EC50')
          AND act.standard_value IS NOT NULL
          AND act.standard_units = 'nM'
        """
        
        logger.info("Executing query (this may take a moment)...")
        df = pd.read_sql_query(query, conn)
        
        logger.info(f"Extracted {len(df)} bioactivity records")
        
        # Save to TSV
        output_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_file, sep='\t', index=False)
        logger.info(f"Saved bioactivity data to {output_file}")
        
        conn.close()
        
    except Exception as e:
        logger.error(f"Error extracting ChEMBL data: {e}")

if __name__ == "__main__":
    extract_chembl_bioactivity()
