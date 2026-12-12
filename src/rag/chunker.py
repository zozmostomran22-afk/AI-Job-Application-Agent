"""Offset-preserving, tokenizer-based chunking; no model inference or network calls."""
import re
from typing import Iterable

STRATEGIES = ('fixed_size', 'section_based')
HEADINGS = {
    'cv': {
        'curriculum vitae':'header', 'professional summary':'summary', 'summary':'summary',
        'professional experience':'experience', 'work experience':'experience', 'experience':'experience',
        'education':'education', 'skills':'skills', 'technical skills':'skills',
        'certifications':'certifications', 'projects':'projects', 'languages':'languages',
    },
    'job_description': {
        'about the company':'company', 'about us':'company', 'about the team':'team', 'who we are':'company',
        'job description':'overview', 'role overview':'overview', 'position summary':'overview', 'job summary':'overview',
        'about the role':'overview', 'the role':'overview', 'overview':'overview', 'what is the role':'overview',
        'responsibilities':'responsibilities', 'key responsibilities':'responsibilities', 'job responsibilities':'responsibilities',
        'duties and responsibilities':'responsibilities', 'what you will do':'responsibilities', 'what you’ll do':'responsibilities',
        "what you'll do":'responsibilities', 'what you will be doing':'responsibilities', 'what you’ll be doing':'responsibilities',
        'qualifications':'qualifications', 'minimum qualifications':'required', 'required qualifications':'required',
        'preferred qualifications':'preferred', 'basic qualifications':'required', 'minimum requirements':'required',
        'required skills':'required', 'required experience':'required', 'requirements':'requirements',
        'job requirements':'requirements', 'preferred requirements':'preferred', 'preferred experience':'preferred',
        'preferred skills':'preferred', 'nice to have':'preferred', 'what we are looking for':'requirements',
        "what we're looking for":'requirements', 'what we’re looking for':'requirements', 'what you bring':'requirements',
        'your experience':'requirements', 'education':'education', 'experience':'experience', 'skills':'skills',
        'our tech stack':'technology', 'technical skills':'skills', 'benefits':'benefits', 'perks and benefits':'benefits',
        'perks & benefits':'benefits', 'compensation':'compensation', 'salary range':'compensation',
        'salary':'compensation', 'work location':'logistics', 'role logistics':'logistics',
        'how to apply':'application', 'equal opportunity employer':'equal_opportunity',
    },
}


def section_ranges(text, document_type):
    """Partition original text by conservative, line-start heading rules. No text normalization."""
    labels = HEADINGS[document_type]
    alternatives = '|'.join(re.escape(x) for x in sorted(labels, key=lambda x: (-len(x), x)))
    # A recognized heading must end at a line boundary, colon or bullet/parenthesis.
    pattern = re.compile(r'(?m)^[ \t]*(?:#{1,6}[ \t]*|\*{1,2}[ \t]*)?(?P<label>'+ alternatives + r')(?:\*{1,2})?(?=[ \t]*(?::|：|[•(]|$))', re.IGNORECASE)
    found = {m.start(): labels[m.group('label').casefold()] for m in pattern.finditer(text)}
    # Recognize a small set of glued headings from HTML-to-text conversion, e.g. Position SummaryUnder.
    if document_type == 'job_description':
        glued = ('Position Summary', 'Job Summary', 'Responsibilities', 'Qualifications', 'Requirements', 'Preferred Qualifications', 'Minimum Qualifications')
        glued_re = re.compile(r'(?m)^[ \t]*(?P<label>'+'|'.join(re.escape(x) for x in sorted(glued, key=len, reverse=True))+r')(?=[A-Z(•])')
        for m in glued_re.finditer(text):
            found.setdefault(m.start(), labels[m.group('label').casefold()])
    if not found:
        return [(0, len(text), 'unsectioned')]
    points = sorted(found.items())
    if points[0][0] > 0:
        if text[:points[0][0]].strip():
            points.insert(0, (0, 'preamble'))
        else:
            points[0] = (0, points[0][1])
    return [(start, points[i+1][0] if i+1 < len(points) else len(text), label)
            for i, (start, label) in enumerate(points)]


def token_windows(encoding, text_length, max_tokens=192, overlap=32):
    """Return char intervals, cutting at word boundaries when feasible; cover all characters."""
    if not 0 <= overlap < max_tokens:
        raise ValueError('Require 0 <= overlap < max_tokens.')
    items = [(a,b,w) for (a,b),w in zip(encoding.offsets, encoding.word_ids) if b > a]
    if not items:
        return [(0, text_length)]
    n = len(items)
    result = []
    i = 0
    while i < n:
        j = min(i + max_tokens, n)
        if j < n:
            original = j
            while j > i+1 and items[j-1][2] == items[j][2] and items[j][2] is not None:
                j -= 1
            if j <= i+1:
                j = original
        start = 0 if i == 0 else items[i][0]
        end = text_length if j == n else items[j][0]
        if end <= start:
            raise ValueError('Non-increasing token offsets.')
        result.append((start, end))
        if j == n:
            break
        next_i = max(i+1, j-overlap)
        while next_i > i+1 and items[next_i-1][2] == items[next_i][2] and items[next_i][2] is not None:
            next_i -= 1
        i = next_i
    return result


def assert_coverage(text, records):
    if not records:
        raise ValueError('No chunks produced.')
    cursor = 0
    for r in sorted(records, key=lambda x:(x['start_char'],x['end_char'])):
        a,b = r['start_char'],r['end_char']
        if not 0 <= a < b <= len(text):
            raise ValueError('Invalid chunk offsets.')
        if a > cursor:
            raise ValueError('Gap in source character coverage.')
        cursor = max(cursor,b)
    if cursor != len(text):
        raise ValueError('Incomplete source character coverage.')


def chunk_batch(documents, tokenizer, max_tokens=192, overlap=32):
    """Return dict of strategy -> records. Documents must contain id, type and unchanged text.
    Split is optional for runtime CV/JD uploads. Text is stored once in the source corpus.
    """
    docs = list(documents)
    if not docs:
        return {s: [] for s in STRATEGIES}
    for d in docs:
        if not isinstance(d['text'],str) or not d['text'].strip():
            raise ValueError(f"Empty text: {d['document_id']}")
        if d['document_type'] not in HEADINGS:
            raise ValueError('Unknown document type.')
    texts = [d['text'] for d in docs]
    whole = tokenizer.encode_batch(texts, add_special_tokens=False)
    sections = [section_ranges(t,d['document_type']) for t,d in zip(texts,docs)]
    # Reuse whole encodings when no section boundaries are found.
    requests = [(i,a,b,label) for i,rs in enumerate(sections) if len(rs)>1 for a,b,label in rs]
    section_enc = tokenizer.encode_batch([texts[i][a:b] for i,a,b,_ in requests],add_special_tokens=False) if requests else []
    by_doc = {i: [] for i in range(len(docs))}
    for (i,a,b,label),enc in zip(requests,section_enc):
        by_doc[i].append((a,b,label,enc))
    result = {s: [] for s in STRATEGIES}
    for i,d in enumerate(docs):
        t = texts[i]
        for strategy, ranges in [('fixed_size',[(0,len(t),'full_document',whole[i])]),
                                 ('section_based',by_doc[i] or [(0,len(t),sections[i][0][2],whole[i])])]:
            records=[]
            for a,b,label,enc in ranges:
                for x,y in token_windows(enc,b-a,max_tokens,overlap):
                    if y <= x:
                        continue
                    number=len(records)
                    records.append({'chunk_id':f"{d['document_id']}::{strategy}::{number:05d}",
                                    'document_id':d['document_id'],'document_type':d['document_type'],
                                    'split':d.get('split','runtime'),'strategy':strategy,
                                    'section':label,'chunk_index':number,'start_char':a+x,'end_char':a+y})
            assert_coverage(t,records)
            result[strategy].extend(records)
    lookup = {d['document_id']:d['text'] for d in docs}
    for strategy, records in result.items():
        slices = [lookup[r['document_id']][r['start_char']:r['end_char']] for r in records]
        # Re-tokenize actual slices in a batch to confirm the embedding input budget.
        for row,enc in zip(records,tokenizer.encode_batch(slices,add_special_tokens=False)):
            row['token_count']=len(enc.ids)
            if row['token_count'] > max_tokens:
                raise ValueError(f"Token budget exceeded: {row['chunk_id']} ({row['token_count']})")
    return result


def materialize_chunk(record, text):
    """Return exact source substring; use it for embeddings, BM25 and citations."""
    a,b = int(record['start_char']),int(record['end_char'])
    if not 0 <= a < b <= len(text):
        raise ValueError('Invalid source offsets.')
    return text[a:b]


def map_evidence(chunks, start, end):
    """Return fully containing and overlapping chunk IDs; distinguish union from containment."""
    if not 0 <= start < end:
        raise ValueError('Invalid evidence offsets.')
    hits = [r for r in chunks if r['start_char'] < end and r['end_char'] > start]
    full = [r['chunk_id'] for r in hits if r['start_char'] <= start and r['end_char'] >= end]
    cursor=start
    for r in sorted(hits,key=lambda x:x['start_char']):
        if r['start_char']>cursor:
            break
        cursor=max(cursor,min(end,r['end_char']))
    return {'full_chunk_ids':full,'overlap_chunk_ids':[r['chunk_id'] for r in hits],'union_covers_span':cursor>=end}
