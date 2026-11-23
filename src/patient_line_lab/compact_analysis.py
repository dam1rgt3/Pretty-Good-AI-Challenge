"""Compact wire format; expand indexed evidence before existing validation.

The model still sees every turn. No summary replaces history, and no model-supplied
index can bypass speaker/interruption or permission validation. Quotes are copied
locally from the cited full turn instead of generated repeatedly in JSON output.
"""
from pydantic import BaseModel, ConfigDict, Field
from .campaign import Observation, Condition
from .extraction import ExtractedFact
from .followup import Followup

class WireModel(BaseModel):
    model_config=ConfigDict(extra='forbid',populate_by_name=True)

class WireEvent(WireModel):
    source: int = Field(alias='s')
    quote: str = Field(alias='q',min_length=1)
    entity: str = Field(alias='e')
    field: str = Field(alias='f')
    kind: Observation.model_fields['kind'].annotation = Field(alias='k')
    value: str = Field(alias='v')
    relation: Observation.model_fields['relation'].annotation = Field(alias='r')
    supporting: list[int] = Field(alias='p')
    channel: Observation.model_fields['channel'].annotation = Field(alias='c')
    target: str = Field(alias='t')
    conditions: list[Condition] = Field(alias='d')
    unresolved: bool = Field(alias='u')

class WireFact(WireModel):
    source: int = Field(alias='s')
    entity: str = Field(alias='e')
    key: str = Field(alias='k')
    value: str = Field(alias='v')
    origin: ExtractedFact.model_fields['origin'].annotation = Field(alias='o')

class WireObjective(WireModel):
    id: str
    status: str
    asked: list[int] = Field(alias='a')
    evidence: list[int] = Field(alias='e')
    triggers: list[int] = Field(alias='t')

class WireResponse(WireModel):
    code: str
    entity: str = Field(alias='e')
    field: str = Field(alias='f')
    source: int = Field(alias='s')

class CompactInterpretation(WireModel):
    followup: Followup | None = None
    events: list[WireEvent]
    facts: list[WireFact]
    uncertainties: list[str]
    objectives: list[WireObjective]
    issue_responses: list[WireResponse]
    office_question: int | None

    def expand(self,turns,context):
        from .adaptive import AdaptiveInterpretation
        def span(index):
            if index < 0 or index >= len(turns):
                raise ValueError('Evidence index outside supplied conversation')
            if turns[index].get('interrupted'):
                raise ValueError('Interrupted evidence')
            return {'turn':index,'quote':turns[index]['text']}
        events=[]
        for e in self.events:
            evidence=span(e.source)
            if e.quote not in evidence['quote']:
                raise ValueError('Event quote absent from indexed turn')
            # Preserve order of multiple corrections/actions in the same turn.
            evidence['quote']=e.quote
            events.append({**evidence,'entity':e.entity,'field':e.field,'kind':e.kind,
                'value':e.quote if e.kind == 'question' and not e.value.strip() else e.value,
                'relation':e.relation,'supporting_spans':[span(i) for i in e.supporting],
                'channel':e.channel,'target':e.target,'conditions':[c.model_dump() for c in e.conditions],
                'scope_unresolved':e.unresolved})
        facts=[]
        for f in self.facts:
            if f.origin=='verified_context':
                # Negative values reference configured context only, never turns.
                i=-f.source-1
                if f.source>=0 or not 0<=i<len(context):
                    raise ValueError('Invalid verified-context index')
                evidence={'turn':-1,'quote':context[i]}
            else:evidence=span(f.source)
            facts.append({**evidence,'entity':f.entity,'key':f.key,'value':f.value,'origin':f.origin})
        return AdaptiveInterpretation.model_validate({
            'extraction':{'events':events,'facts':facts,'uncertainties':self.uncertainties},
            'objectives':[{'id':o.id,'status':o.status,'asked':[span(i) for i in o.asked],
                'evidence':[span(i) for i in o.evidence],'trigger_evidence':[span(i) for i in o.triggers],
                'reason':'Supported by indexed source turns; see evidence.'} for o in self.objectives],
            'issue_responses':[{'code':r.code,'entity':r.entity,'field':r.field,'clarification':span(r.source)} for r in self.issue_responses],
            'office_question':span(self.office_question) if self.office_question is not None else None,
            'followup':self.followup})

WIRE_PROMPT='''
Use the compact wire schema. Source s is the original zero-based turn index. Full
source text is attached locally and validated after generation, so do NOT repeat
quotations in values or uncertainties. Events alone include q, a SHORT exact
substring anchoring that specific event within its turn, to retain within-turn
correction/action ordering. Other evidence uses full-turn indices. Values are short normalized semantic values.
For verified_context facts ONLY use s=-1 for first context item, -2 for second, etc.
Otherwise all sources are nonnegative original turn indices, never future turns.
Events: e=entity, f=field, k=kind, v=value, r=relation, p=earlier supporting turn
indices, c=channel, t=target, d=conditions, u=scope_unresolved. Preserve all scoped
permissions, restrictions, corrections and concrete action stages; omit redundant
question events when already represented by objectives. Facts: e=entity, k=key,
v=value, o=origin. Keep relevant facts attributed, including corrected older claims.
Objective a=patient question indices, e=office evidence indices, t=trigger indices.
Use all necessary indices but do not repeat identical evidence. issue_responses
s is the patient's later clarification index; code must match a real finding.
office_question is a single latest turn index or null. Valid objective status values:
open, pending, pending_external, answered, limitation, inactive. Reasons are reconstructed locally from
evidence; no prose rationale is needed. Use concise uncertainties without duplicating
the conversation. The compact format changes serialization, NOT the semantic rules.
'''
