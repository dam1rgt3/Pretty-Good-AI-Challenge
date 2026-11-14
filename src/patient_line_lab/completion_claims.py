"""Scenario opt-in guard for new unrequested completion claims, not availability."""
import re

def latest_unanswered_completion(case,turns):
    terms=case.get('unrequested_completion_terms',[])
    if not terms or not turns or turns[-1]['speaker']!='office' or turns[-1].get('interrupted'):
        return None
    text=turns[-1]['text'].lower().replace('\u2019',"'")
    verbs=case.get('unrequested_completion_verbs',['booked','reserved','arranged'])
    for clause in re.split(r'[.!?;]|\bbut\b|,\s*so\b',text):
        if re.search(r"\b(?:not|no|nothing|never|haven't|hasn't|isn't|aren't|cannot|can't|if|before|until|would|could|can|need|needs|must|should)\b",clause):
            continue
        if (any(re.search(r'\b'+re.escape(t)+r'\b',clause) for t in terms)
            and any(re.search(r'\b'+re.escape(v)+r'\b',clause) for v in verbs)
            and re.search(r"\b(?:is|are|was|were|been|have|has|i|we|your)\b",clause)):
            return len(turns)-1
    return None
