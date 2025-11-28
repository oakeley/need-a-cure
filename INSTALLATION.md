# Installation Guide

## System Requirements

- Python 3.11
- conda package manager
- Internet connection for external API access
- Ollama (for natural language queries)
- pandoc (if you want a PDF report)
- Latex (if you want a PDF report)

## Step-by-Step Installation

### 1. Create Virtual Environment (Recommended)

```bash
# Create virtual environment
conda create -n needcure python==3.11
mkdir -p ~/anaconda3/envs/needcure/etc/conda/activate.d
echo "export PYTHONPATH=$PWD:"'$PYTHONPATH' > ~/anaconda3/envs/needcure/etc/conda/activate.d/env_vars.sh
mkdir -p ~/anaconda3/envs/needcure/etc/conda/deactivate.d
echo 'unset PYTHONPATH' > ~/anaconda3/envs/needcure/etc/conda/deactivate.d/env_vars.sh

# Activate on Linux/macOS
conda activate needcure
```

### 3. Install Dependencies

```bash
conda install pip
pip install -r requirements.txt
conda install faiss-gpu BeautifulSoup4
```

### 4. Install Ollama

#### Option A: Using curl (Linux/macOS)

```bash
curl -fsSL https://ollama.ai/install.sh | sh
```

#### Option B: Manual installation

1. Download from https://ollama.ai
2. Follow platform-specific instructions
3. Verify installation: `ollama --version`

### 5. Download Ollama Model

```bash
# Pull the default model (mistral:7b)
ollama pull mistral:7b

# Or choose another model and update config.json
```

### 6. Start Ollama Service

```bash
ollama serve
```

Keep this terminal window open. Ollama must be running for natural language queries.

### 7. Install Neo4J (needs Docker and Docker-compose)

```bash
docker-compose -f docker-compose-neo4j.yml up
```

Keep this terminal window open. This docker container must be up and running to use need-a-cure. You can start it by re-issuing this command

### 9. Get Data

#### Clinical Trials Data

Copy a trials.json file from the outputs of https://github.com/oakeley/clinicaltrials and replace trials.json_placeholder

#### CHEMBL

```bash
cd ./data/chembl/
bash get_chembl.sh
cd ..
```

#### OpenTargets

```bash
cd ./opentargets/
bash get_opentargets.sh
cd ..
```

#### MPG Data

```bash
bash getData.sh
cd ..
```

### 9. Initialize System

```bash
python run_neo4j_setup.py

# Quick test (optional)
python build_tokenized_graph.py --skip-embeddings --skip-reconciliation --max-records 10 --workers 20

# Full graph - may take a while
python build_tokenized_graph.py --workers 4
```

#### Backup database (make sure Docker container is running)

Check the instance name:

$ docker ps --format "table {{.Names}}\t{{.Image}}\t{{.Status}}"
NAMES        IMAGE                                  STATUS
neo4jneed    neo4j:latest                           Up 33 seconds

# Make a dump folder

docker exec -it neo4jneed mkdir -p /data/dumps

docker stop neo4jneed

docker run --rm \
  -v need_neo4j_data:/data \
  -v $(pwd):/backups \
  neo4j:latest \
  neo4j-admin database dump neo4j --to-path=/backups


#### If you can't build the graph you can try 
This will build the graph and token index, if you have lots of cores then increase the number of workers... It may need a lot of RAM "sorry". If you run out of RAM then try reducing/removing the --workers parameter

### 10. Run a simple query

```bash
python analyze_disease_tokenized.py --disease "diabetes" --query "insulin resistance mechanisms"

python analyze_disease_tokenized.py --disease "alzeheimer's" --query "unmet medical need and potential therapies from other neurological diseases"
```

#### Run a target validation query

```bash
python analyze_disease_tokenized.py --disease "cancer" --query "indentify solid tumors that might be treated by car-t" --discover-targets
```

