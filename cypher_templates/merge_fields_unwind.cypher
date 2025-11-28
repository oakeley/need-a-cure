// Parameters:
// $fields = [
//   { field_id: "ds1.rec123.field_gene", record_id: "rec123", source_id: "ds1", field_name: "gene", raw: "BRCA1 gene mutation", tokens: [{lemma:"brca1", token:"brca1", count:1, hash:"..."} , ...] },
//   ...
// ]

UNWIND $fields AS fld
MERGE (df:DataField {id: fld.field_id})
SET df.field_name = fld.field_name, df.raw_value = fld.raw, df.record_id = fld.record_id

// create record & source if needed
MERGE (r:Record {id: fld.record_id})
MERGE (s:DataSource {id: fld.source_id})
MERGE (s)-[:HAS_RECORD]->(r)
MERGE (r)-[:HAS_FIELD]->(df)

// create words and relationships
WITH df, fld
UNWIND fld.tokens AS t
MERGE (w:Word {lemma: t.lemma})
ON CREATE SET w.token = t.token, w.hash = t.hash
MERGE (df)-[c:CONTAINS_WORD]->(w)
ON CREATE SET c.count = t.count, c.tfidf = t.tfidf
ON MATCH SET c.count = coalesce(c.count,0) + t.count, c.tfidf = coalesce(c.tfidf, 0) + t.tfidf
