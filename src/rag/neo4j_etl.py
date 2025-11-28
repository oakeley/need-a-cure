import os
import math
import json
import hashlib
from concurrent.futures import ProcessPoolExecutor
from neo4j import GraphDatabase
import spacy
from sklearn.feature_extraction.text import TfidfVectorizer

# Load spaCy model. Ensure 'en_core_web_sm' is installed.
try:
    nlp = spacy.load("en_core_web_sm", disable=["ner","parser"])
except OSError:
    print("Downloading en_core_web_sm...")
    from spacy.cli import download
    download("en_core_web_sm")
    nlp = spacy.load("en_core_web_sm", disable=["ner","parser"])

STOP = nlp.Defaults.stop_words

def canonicalize(text):
    if not isinstance(text, str):
        text = str(text)
    txt = text.lower()
    # remove punctuation (simple)
    txt = "".join(ch if ch.isalnum() or ch.isspace() else " " for ch in txt)
    return txt

def tokenize_and_lemmatize(text):
    t = canonicalize(text)
    doc = nlp(t)
    tokens=[]
    for tok in doc:
        if not tok.is_alpha: 
            continue
        lemma = tok.lemma_.strip()
        if lemma == "" or lemma in STOP: 
            continue
        tokens.append(lemma)
    return tokens

def token_to_obj(token):
    h = hashlib.md5(token.encode("utf8")).hexdigest()
    return {"lemma": token, "token": token, "hash": h, "count": 1, "tfidf": 0.0}

class Neo4jETL:
    def __init__(self, uri, user, pwd, batch_size=1000):
        self.driver = GraphDatabase.driver(uri, auth=(user, pwd), max_connection_lifetime=3600)
        self.batch_size = batch_size
        self.cypher_template_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "cypher_templates", "merge_fields_unwind.cypher")

    def close(self):
        self.driver.close()

    def ingest_field_batch(self, field_objs):
        # field_objs: list of dicts { field_id, record_id, source_id, field_name, raw, tokens:[...]}
        if not field_objs:
            return
        with self.driver.session() as session:
            session.execute_write(self._ingest_tx, field_objs, self.cypher_template_path)

    @staticmethod
    def _ingest_tx(tx, field_objs, cypher_path):
        with open(cypher_path) as f:
            cypher = f.read()
        # pass field_objs as $fields param
        tx.run(cypher, fields=field_objs)

def process_record_to_field_obj(record):
    # record: dict mapping fieldname->value, plus ids
    # Expected record structure: {"id":..., "source_id":..., "fields": { "title": "...", "desc": "..." }}
    out=[]
    if "fields" not in record:
        return out
        
    import numpy as np
        
    for fname, raw in record["fields"].items():
        # Handle numpy arrays and lists safely
        is_empty = False
        if raw is None:
            is_empty = True
        elif isinstance(raw, (list, tuple, np.ndarray)):
            if len(raw) == 0:
                is_empty = True
        elif isinstance(raw, str):
            if not raw.strip():
                is_empty = True
        elif not raw: # Fallback for other types
            if raw == 0 or raw == 0.0:
                is_empty = False
            else:
                is_empty = True
                
        if is_empty:
            continue
            
        # Convert to string for tokenization
        if isinstance(raw, (list, tuple, np.ndarray)):
            # Join elements with space
            text_val = " ".join([str(x) for x in raw if x is not None])
        else:
            text_val = str(raw)
            
        toks = tokenize_and_lemmatize(text_val)
        if not toks:
            continue
            
        token_objs = []
        # Simple count for now, TF-IDF needs corpus-wide stats or can be approximated/updated later
        # For this ETL, we'll just send count=1 for each occurrence or aggregate locally
        from collections import Counter
        counts = Counter(toks)
        
        for t, count in counts.items():
            obj = token_to_obj(t)
            obj["count"] = count
            token_objs.append(obj)
            
        field_id = f"{record['source_id']}.{record['id']}.{fname}"
        out.append({
            "field_id": field_id,
            "record_id": record["id"],
            "source_id": record["source_id"],
            "field_name": fname,
            "raw": text_val[:1000], # Truncate raw if too long to save space/bandwidth
            "tokens": token_objs
        })
    return out
