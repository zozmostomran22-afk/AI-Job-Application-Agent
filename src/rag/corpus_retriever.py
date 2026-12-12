"""Local full-corpus research index, partitioned by split. Never use for live user evidence."""
from pathlib import Path
import sqlite3
from time import perf_counter
import numpy as np
import faiss
from src.rag.retriever import lexical_tokens, reciprocal_rank_fusion

SPLITS=('train','dev','model_test','workflow_test')
FIELDS=('chunk_id','document_id','document_type','split','strategy','section','chunk_index','start_char','end_char','token_count')

def fts_tokens(text):
    # Injective mapping; punctuation-bearing skills remain individual lexical terms.
    return ['w'+t if t.isascii() and t.isalnum() else 's'+t.encode('utf-8').hex() for t in lexical_tokens(text)]

def fts_query(query):
    return ' OR '.join('"'+t+'"' for t in sorted(set(fts_tokens(query))))

def init_database(conn):
    conn.execute('CREATE TABLE IF NOT EXISTS chunks (rowid INTEGER PRIMARY KEY, chunk_id TEXT UNIQUE NOT NULL, document_id TEXT NOT NULL, document_type TEXT NOT NULL, split TEXT NOT NULL, strategy TEXT NOT NULL, section TEXT NOT NULL, chunk_index INTEGER NOT NULL, start_char INTEGER NOT NULL, end_char INTEGER NOT NULL, token_count INTEGER NOT NULL, part TEXT NOT NULL, vector_row INTEGER NOT NULL)')
    conn.execute('CREATE INDEX IF NOT EXISTS document_lookup ON chunks(document_id)')
    conn.execute('CREATE TABLE IF NOT EXISTS completed_parts (part TEXT PRIMARY KEY, n INTEGER NOT NULL)')
    for split in SPLITS:
        conn.execute(f"CREATE VIRTUAL TABLE IF NOT EXISTS fts_{split} USING fts5(words, content='')")
    conn.commit()

def append_part(conn, part, rows, texts, base_id):
    if len(rows)!=len(texts): raise ValueError('Row/text count mismatch.')
    # A single SQLite transaction: no partial part is marked as complete.
    with conn:
        conn.executemany('INSERT INTO chunks VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)',
            ((base_id+i,*(r[k] for k in FIELDS),part,i) for i,r in enumerate(rows)))
        for split in SPLITS:
            conn.executemany(f'INSERT INTO fts_{split}(rowid,words) VALUES (?,?)',
                ((base_id+i,' '.join(fts_tokens(t))) for i,(r,t) in enumerate(zip(rows,texts)) if r['split']==split))
        conn.execute('INSERT INTO completed_parts VALUES (?,?)',(part,len(rows)))

def sparse_rank(conn,query,split,depth):
    if split not in SPLITS or depth<1: raise ValueError('Invalid split or depth.')
    q=fts_query(query)
    if not q: return {}
    table='fts_'+split
    # SQLite FTS5 bm25 has negative scores, so convert to higher-is-better.
    return {int(i):-float(score) for i,score in conn.execute(f'SELECT rowid,bm25({table}) AS score FROM {table} WHERE {table} MATCH ? ORDER BY score,rowid LIMIT ?', (q,depth))}

class CorpusRetriever:
    """Research-only exact dense search + split-specific FTS5 BM25 + RRF."""
    def __init__(self,root,strategy,parts,dimension=384):
        self.root=Path(root)/strategy; self.parts=list(parts); self.dimension=dimension
        self.conn=sqlite3.connect(self.root/'lexical.sqlite3'); self.conn.row_factory=sqlite3.Row
        if self.conn.execute('SELECT count(*) FROM completed_parts').fetchone()[0]!=len(self.parts):
            self.conn.close(); raise ValueError('Corpus lexical index incomplete.')
    def close(self): self.conn.close()
    def row(self,i):
        r=self.conn.execute('SELECT * FROM chunks WHERE rowid=?',(int(i),)).fetchone()
        if r is None: raise ValueError('Missing indexed chunk.')
        return {k:r[k] for k in FIELDS}
    def vectors_for(self,rows):
        # Preserve input order; caller passes only the authorized current pair.
        out=np.empty((len(rows),self.dimension),dtype=np.float32); grouped={}
        for j,r in enumerate(rows):
            loc=self.conn.execute('SELECT * FROM chunks WHERE chunk_id=?',(r['chunk_id'],)).fetchone()
            if loc is None or any(loc[k]!=r[k] for k in FIELDS): raise ValueError('Chunk metadata mismatch.')
            grouped.setdefault(loc['part'],[]).append((j,loc['vector_row']))
        for part,positions in grouped.items():
            v=np.load(self.root/f'{part}.npy',mmap_mode='r',allow_pickle=False)
            for j,i in positions: out[j]=v[i]
            del v
        return out
    def rank_batch(self,queries,qvectors,split,depth=20,rrf_k=60):
        if split not in SPLITS or depth<1: raise ValueError('Invalid split/depth.')
        qvectors=np.ascontiguousarray(qvectors,dtype=np.float32)
        if qvectors.shape!=(len(queries),self.dimension) or not np.isfinite(qvectors).all() or not np.allclose(np.linalg.norm(qvectors,axis=1),1,atol=1e-4): raise ValueError('Invalid normalized query vectors.')
        dense=[{} for _ in queries]; load=0.; search=0.
        for part in self.parts:
            t=perf_counter(); idx=faiss.read_index(str(self.root/f'{part}.{split}.faiss')); load+=perf_counter()-t
            if idx.d!=self.dimension: raise ValueError('Index dimension mismatch.')
            if idx.ntotal:
                t=perf_counter(); scores,ids=idx.search(qvectors,min(depth,idx.ntotal)); search+=perf_counter()-t
                for j in range(len(queries)):
                    dense[j].update({int(i):float(s) for i,s in zip(ids[j],scores[j]) if i>=0})
            del idx
        results=[]
        for query,ds in zip(queries,dense):
            t=perf_counter(); dr=sorted(ds,key=lambda i:(-ds[i],i))[:depth]; merge=perf_counter()-t
            t=perf_counter(); ss=sparse_rank(self.conn,query,split,depth); sr=list(ss); sparse=perf_counter()-t
            t=perf_counter(); hs=reciprocal_rank_fusion([dr,sr],rrf_k); hr=sorted(hs,key=lambda i:(-hs[i],i))[:depth]; fusion=perf_counter()-t
            def hits(order,scores):
                out=[]
                for rank,i in enumerate(order,1):
                    r=self.row(i)
                    if r['split']!=split: raise ValueError('Split scope violation.')
                    out.append({**r,'rank':rank,'score':float(scores[i])})
                return out
            results.append(({'dense':hits(dr,ds),'bm25':hits(sr,ss),'hybrid':hits(hr,hs)},
                {'dense_search_seconds':search/max(1,len(queries))+merge,'bm25_search_seconds':sparse,'rrf_seconds':fusion,'dense_index_load_seconds_amortized':load/max(1,len(queries))}))
        return results
