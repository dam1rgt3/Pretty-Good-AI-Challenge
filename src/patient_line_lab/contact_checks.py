"""Conservative, evidence-based detection of caller numbers offered as office contacts."""
import re

WORDS = dict(zip('zero one two three four five six seven eight nine'.split(), '0123456789'))
WORDS['oh'] = '0'


def phone_numbers(text):
    normalized = re.sub(r'\b(?:' + '|'.join(WORDS) + r')\b',
                        lambda m: WORDS[m[0].lower()], text, flags=re.I)
    for match in re.finditer(r'(?<!\d)\+?\d(?:[\s().-]*\d){9,10}(?!\d)', normalized):
        digits = re.sub(r'\D', '', match[0])
        if len(digits) == 11 and digits.startswith('1'):
            digits = digits[1:]
        if len(digits) == 10:
            yield digits


def contact_collisions(turns, callback):
    known = next(phone_numbers(callback or ''), None)
    if not known:
        return []
    hits = []
    for i, turn in enumerate(turns):
        if turn['speaker'] != 'office' or turn.get('interrupted'):
            continue
        text = turn['text']
        if known not in set(phone_numbers(text)):
            continue
        context = None
        attribution_text = text
        if i and turns[i-1]['speaker'] == 'office' and not turns[i-1].get('interrupted'):
            prior = turns[i-1]
            gap = turn.get('elapsed_seconds', 0) - prior.get('elapsed_seconds', 0)
            if (0 <= gap <= 5 and not list(phone_numbers(prior['text']))
                    and re.search(r'(?:number (?:is|at)|(?:clinic|office) at)\s*[:.,]?$', prior['text'], re.I)):
                attribution_text = prior['text'] + ' ' + text
                context = {'context_turn': i-1, 'context_quote': prior['text']}
        # Require a positive office-contact assertion, not a callback readback.
        attribution = re.search(
            r'(?:main|clinic|office|billing|front desk).{0,65}(?:phone number|number|contact).{0,80}(?:is|at)|'
            r'(?:reach|contact) (?:the |our )?(?:clinic|office|billing|front desk).{0,30}at|'
            r'you can call.{0,100}(?:billing|follow.up)', attribution_text, re.I)
        if not attribution or re.search(r"(?:not|isn't|is not) (?:the |our )?(?:clinic|office|billing)|your (?:callback|phone) number", attribution_text, re.I):
            continue
        hits.append({'turn_index': i, 'exact_text': text, 'number': known, **(context or {})})
    return hits


def needs_contact_correction(turns, callback):
    hits = contact_collisions(turns, callback)
    if not hits:
        return False
    # One correction is enough; do not trap a caller in a repeated argument.
    return not any(t['speaker'] == 'patient' and not t.get('interrupted') and re.search(
        r'(?:my|mine|calling from).{0,25}(?:number|phone)|(?:number).{0,25}(?:mine|my)', t['text'], re.I)
        for t in turns[hits[0]['turn_index'] + 1:])
