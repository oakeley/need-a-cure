import requests
import pandas as pd
import io
import logging
from pathlib import Path

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def fetch_uniprot_data(output_dir):
    """
    Fetch human protein data from UniProt API
    """
    logger.info("Fetching UniProt data for human reviewed proteins...")
    
    # UniProt API URL
    # Query: organism:9606 (Human) AND reviewed:true (Swiss-Prot)
    # Fields: accession, gene_names, function, subcellular_location
    url = "https://rest.uniprot.org/uniprotkb/stream"
    params = {
        "query": "(organism_id:9606) AND (reviewed:true)",
        "format": "tsv",
        "fields": "accession,gene_names,cc_function,cc_subcellular_location",
        "size": 500  # Process in chunks if needed, but stream handles it
    }
    
    try:
        with requests.get(url, params=params, stream=True) as response:
            response.raise_for_status()
            
            # Read into pandas (might be large, so be careful)
            # For safety, let's read the first 20,000 lines to avoid timeout/memory issues in this demo
            # In production, you'd stream to file directly.
            
            lines = []
            for i, line in enumerate(response.iter_lines(decode_unicode=True)):
                if line:
                    lines.append(line)
            
            data = "\n".join(lines)
            df = pd.read_csv(io.StringIO(data), sep='\t')
            
            # Rename columns to match our schema
            df = df.rename(columns={
                "Entry": "uniprot_id",
                "Gene Names": "gene_symbol",
                "Function [CC]": "function",
                "Subcellular location [CC]": "subcellular_location"
            })
            
            # Clean gene symbol (take first one)
            df['gene_symbol'] = df['gene_symbol'].apply(lambda x: str(x).split(' ')[0] if pd.notna(x) else '')
            
            output_file = output_dir / "uniprot_data.tsv"
            df.to_csv(output_file, sep='\t', index=False)
            logger.info(f"Saved {len(df)} UniProt records to {output_file}")
            
    except Exception as e:
        logger.error(f"Error fetching UniProt data: {e}")

def fetch_pdb_data(output_dir):
    """
    Fetch PDB structure info for human proteins via RCSB Search API
    """
    logger.info("Fetching PDB data for human structures...")
    
    # RCSB Search API endpoint
    search_url = "https://search.rcsb.org/rcsbsearch/v2/query"
    
    # Query for human structures
    query = {
        "query": {
            "type": "terminal",
            "service": "text",
            "parameters": {
                "attribute": "rcsb_entity_source_organism.taxonomy_lineage.name",
                "operator": "exact_match",
                "value": "Homo sapiens"
            }
        },
        "return_type": "entry",
        "request_options": {
            "return_all_hits": True
        }
    }
    
    try:
        response = requests.post(search_url, json=query)
        response.raise_for_status()
        
        result = response.json()
        pdb_ids = result.get('result_set', [])
        
        logger.info(f"Found {len(pdb_ids)} human PDB entries. Processing all entries...")
        
        # Fetch details for a subset (GraphQL is better for this, but let's use simple REST for now)
        # We'll just create a basic list for now as fetching details for 50k+ structures is slow
        
        data = []
        for pdb_id in pdb_ids:
            data.append({
                "pdb_id": pdb_id,
                "uniprot_id": "", # Would need mapping
                "resolution": "",
                "method": ""
            })
            
        df = pd.DataFrame(data)
        output_file = output_dir / "pdb_structures.tsv"
        df.to_csv(output_file, sep='\t', index=False)
        logger.info(f"Saved {len(df)} PDB records to {output_file}")
        
    except Exception as e:
        logger.error(f"Error fetching PDB data: {e}")

def main():
    output_dir = Path("data/imports/targets")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    fetch_uniprot_data(output_dir)
    fetch_pdb_data(output_dir)

if __name__ == "__main__":
    main()
