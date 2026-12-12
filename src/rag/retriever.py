"""Local, document-scoped retrieval. No external inference or reference-label features."""
from collections import Counter
from math import log
import re
from time import perf_counter
import numpy as np
import faiss
import torch
from src.rag.chunker import chunk_batch, materialize_chunk
from src.schemas.chunk import Chunk

QUERY_PREFIX = 'Represent this sentence for searching relevant passages: '

def lexical_tokens(text):
    # Preserve common technical skill spellings (C++, C#, .NET), split other punctuation.
    return re.findall(r'\.net\b|[a-z0-9]+(?:\+\+|#)|[a-z0-9]+',text.casefold())

class BM25Index:
    def __init__(self,texts,k1=1.5,b=0.75):
        self.k1=float(k1); self.b=float(b)
        self.counters=[Counter(lexical_tokens(t)) for t in texts]
        self.lengths=np.array([sum(c.values()) for c in self.counters],dtype=np.float64)
        self.avgdl=float(self.lengths.mean()) if len(self.lengths) else 0.0
        df=Counter(term for c in self.counters for term in c)
        n=len(texts)
        self.idf={t:log(1+(n-d+0.5)/(d+0.5)) for t,d in df.items()}
    def scores(self,query):
        out=np.zeros(len(self.counters),dtype=np.float64)
        if not self.avgdl: return out
        terms=set(lexical_tokens(query))
        for i,c in enumerate(self.counters):
            norm=self.k1*(1-self.b+self.b*self.lengths[i]/self.avgdl)
            for term in sorted(terms):
                tf=c.get(term,0)
                if tf: out[i]+=self.idf[term]*tf*(self.k1+1)/(tf+norm)
        return out

class BGEEncoder:
    def __init__(self,tokenizer,model,batch_size=16,dimension=384,max_length=512,query_prefix=QUERY_PREFIX):
        self.tokenizer=tokenizer; self.model=model.to('cpu').eval()
        self.batch_size=batch_size; self.dimension=dimension; self.max_length=max_length; self.query_prefix=query_prefix
    def encode(self,texts,is_query=False):
        if not texts: return np.empty((0,self.dimension),dtype=np.float32)
        rows=[]
        for i in range(0,len(texts),self.batch_size):
            part=texts[i:i+self.batch_size]
            if is_query: part=[self.query_prefix+t for t in part]
            inputs=self.tokenizer(part,padding=True,truncation=False,return_tensors='pt')
            if inputs['input_ids'].shape[1]>self.max_length: raise ValueError('Embedding input exceeds model token budget; split it explicitly.')
            with torch.inference_mode():
                vec=self.model(**inputs).last_hidden_state[:,0]
                vec=torch.nn.functional.normalize(vec,p=2,dim=1)
            rows.append(vec.cpu().numpy().astype(np.float32))
        out=np.ascontiguousarray(np.concatenate(rows,axis=0))
        if out.shape!=(len(texts),self.dimension) or not np.isfinite(out).all(): raise ValueError('Invalid embeddings.')
        return out

def reciprocal_rank_fusion(rankings,k=60):
    if k<=0: raise ValueError('RRF k must be positive.')
    scores={}
    for ranking in rankings:
        seen=set()
        for rank,key in enumerate(ranking,1):
            if key in seen: raise ValueError('Duplicate ranking key.')
            seen.add(key); scores[key]=scores.get(key,0.0)+1/(k+rank)
    return scores

class ScopedRetriever:
    def __init__(self,documents,chunks,encoder,embeddings=None,k1=1.5,b=0.75):
        # A scope contains exactly a current CV and JD, never other applicants.
        if len(documents)!=2 or {v['document_type'] for v in documents.values()}!={'cv','job_description'}:
            raise ValueError('Exactly one CV and one JD are required.')
        self.documents=documents; self.encoder=encoder
        self.rows=sorted([Chunk.model_validate(r).model_dump() for r in chunks],key=lambda r:r['chunk_id'])
        if not self.rows or len({r['chunk_id'] for r in self.rows})!=len(self.rows): raise ValueError('Empty or duplicate chunks.')
        if {r['document_id'] for r in self.rows}!=set(documents): raise ValueError('Chunk scope mismatch.')
        if len({r['strategy'] for r in self.rows})!=1: raise ValueError('Use one chunking strategy per index.')
        for r in self.rows:
            d=documents[r['document_id']]
            if r['document_type']!=d['document_type'] or r['split']!=d.get('split','runtime'):
                raise ValueError('Chunk metadata mismatch.')
        self.rows=[r for r in self.rows if r['token_count']>0]
        if {r['document_id'] for r in self.rows}!=set(documents): raise ValueError('Both documents must contain searchable text.')
        self.texts=[materialize_chunk(r,documents[r['document_id']]['text']) for r in self.rows]
        self.keys=[r['chunk_id'] for r in self.rows]
        self.by_id={r['chunk_id']:i for i,r in enumerate(self.rows)}
        vec=encoder.encode(self.texts) if embeddings is None else embeddings
        self.embeddings=np.ascontiguousarray(vec,dtype=np.float32)
        if self.embeddings.shape!=(len(self.rows),encoder.dimension) or not np.isfinite(self.embeddings).all(): raise ValueError('Embedding shape/value mismatch.')
        if not np.allclose(np.linalg.norm(self.embeddings,axis=1),1,atol=1e-4): raise ValueError('Expected normalized embeddings.')
        self.index=faiss.IndexFlatIP(encoder.dimension); self.index.add(self.embeddings)
        self.bm25=BM25Index(self.texts,k1,b)
    def rank(self,query,depth=20,rrf_k=60,query_embedding=None,include_text=True):
        if not isinstance(query,str) or not query.strip() or depth<1: raise ValueError('Nonempty query and positive depth required.')
        times={}; start=perf_counter()
        q=self.encoder.encode([query],is_query=True) if query_embedding is None else np.ascontiguousarray(query_embedding,dtype=np.float32)
        if q.shape!=(1,self.encoder.dimension) or not np.isfinite(q).all() or not np.allclose(np.linalg.norm(q,axis=1),1,atol=1e-4): raise ValueError('Invalid query embedding.')
        times['query_embedding_seconds']=perf_counter()-start
        start=perf_counter()
        # Rank all scoped chunks, then truncate. Deterministic tie-breaking by chunk ID.
        scores,indices=self.index.search(q,len(self.rows))
        dense={self.keys[int(i)]:float(s) for s,i in zip(scores[0],indices[0]) if i>=0}
        dense_rank=sorted(dense,key=lambda k:(-dense[k],k))[:depth]
        times['dense_search_seconds']=perf_counter()-start
        start=perf_counter()
        sparse={k:float(s) for k,s in zip(self.keys,self.bm25.scores(query)) if s>0}
        sparse_rank=sorted(sparse,key=lambda k:(-sparse[k],k))[:depth]
        times['bm25_search_seconds']=perf_counter()-start
        start=perf_counter()
        hybrid=reciprocal_rank_fusion([dense_rank,sparse_rank],rrf_k)
        hybrid_rank=sorted(hybrid,key=lambda k:(-hybrid[k],k))[:depth]
        times['rrf_seconds']=perf_counter()-start
        def hits(keys,scores):
            out=[]
            for rank,k in enumerate(keys,1):
                i=self.by_id[k]; r={**self.rows[i],'rank':rank,'score':float(scores[k])}
                if include_text: r['text']=self.texts[i]
                out.append(r)
            return out
        return {'dense':hits(dense_rank,dense),'bm25':hits(sparse_rank,sparse),'hybrid':hits(hybrid_rank,hybrid)},times

def build_runtime_retriever(cv_text,job_text,chunk_tokenizer,encoder,strategy='fixed_size',max_tokens=192,overlap=32):
    if not isinstance(cv_text,str) or not cv_text.strip() or not isinstance(job_text,str) or not job_text.strip():
        raise ValueError('Both current documents must be nonempty.')
    docs=[{'document_id':'CURRENT_CV','document_type':'cv','split':'runtime','text':cv_text},
          {'document_id':'CURRENT_JD','document_type':'job_description','split':'runtime','text':job_text}]
    chunks=chunk_batch(docs,chunk_tokenizer,max_tokens,overlap)[strategy]
    return ScopedRetriever({d['document_id']:d for d in docs},chunks,encoder)
