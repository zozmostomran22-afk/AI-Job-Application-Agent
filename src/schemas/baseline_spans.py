"""Deterministic source-span citation protocol for the single-LLM baseline."""
import re
from copy import deepcopy
from .baseline import validate_baseline

def wire_schema(final_schema):
    schema=deepcopy(final_schema)
    schema['$defs']['Citation']['properties']={'span_id':{'type':'string','title':'Span Id'}}
    schema['$defs']['Citation']['required']=['span_id']
    return schema

def build_span_payload(payload):
    mapping={}
    documents=[]
    for d in payload['documents']:
        spans=[]
        for c in d['chunks']:
            text=c['text']
            # All non-whitespace source content is retained, with no retrieval or selection.
            boundaries=[0]+[m.end() for m in re.finditer(r'\n+|(?<=[.!?;])\s+',text)]+[len(text)]
            for a,b in zip(boundaries,boundaries[1:]):
                segment=text[a:b]
                if not segment.strip(): continue
                quote=segment.strip()
                sid=f'S{len(mapping)+1:05d}'
                assert quote in text
                mapping[sid]={'chunk_id':c['chunk_id'],'quote':quote}
                spans.append({'span_id':sid,'text':quote})
        documents.append({'document_id':d['document_id'],'document_type':d['document_type'],'spans':spans})
    return {'user_request':payload.get('user_request',''),'documents':documents},mapping

def resolve_wire_output(raw,payload):
    _,mapping=build_span_payload(payload)
    def convert(c):
        if not isinstance(c,dict) or set(c)!={'span_id'} or not isinstance(c['span_id'],str):
            raise ValueError('Citation must contain exactly one span_id.')
        sid=c['span_id']
        if sid not in mapping: raise ValueError('Unknown span_id; select an ID from the supplied source list.')
        return dict(mapping[sid])
    result=deepcopy(raw)
    for r in result['requirements']:
        for field in ('job_evidence','cv_evidence'):
            r[field]=[convert(c) for c in r[field]]
    for r in result['cover_letter']+result['claims_to_verify']:
        r['citations']=[convert(c) for c in r['citations']]
    return validate_baseline(result,payload)
