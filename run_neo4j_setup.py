import os
from neo4j import GraphDatabase

NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "password")

def run_setup():
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    
    with open("cypher_templates/neo4j_setup.cypher") as f:
        cypher = f.read()
        
    statements = cypher.split(";")
    
    with driver.session() as session:
        for stmt in statements:
            stmt = stmt.strip()
            if stmt:
                print(f"Running: {stmt}")
                session.run(stmt)
                
    driver.close()
    print("Setup complete.")

if __name__ == "__main__":
    run_setup()
