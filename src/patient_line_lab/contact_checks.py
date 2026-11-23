"""Conservative, evidence-based detection of caller numbers offered as office contacts."""
import re

WORDS = dict(zip('zero one two three four five six seven eight nine'.split(), '0123456789'))
WORDS['oh'] = '0'
# The demo desk sometimes identifies itself by its practice name instead of "the clinic".
PRACTICE_OFFER = re.compile(r'(?:^|[.!]\s+)\s*you can (?:reach|contact) pivot point orthop(?:ae|e)dics at\s*', re.I)


def normalize_digits(text):
    return re.sub(r'\b(?:' + '|'.join(WORDS) + r')\b',
                  lambda m: WORDS[m[0].lower()], text, flags=re.I)


def phone_numbers(text):
    normalized = normalize_digits(text)
    for match in re.finditer(r'(?<!\d)\+?\d(?:[\s().-]*\d){9,10}(?!\d)', normalized):
        digits = re.sub(r'\D', '', match[0])
        if len(digits) == 11 and digits.startswith('1'):
            digits = digits[1:]
        if len(digits) == 10:
            yield digits


def office_readback(turns, index):
    """Recover the spoken number when STT splits an attribution or the digits themselves."""
    start = index
    text = turns[index]['text']
    while start and re.match(r'^\s*[+(]?\d', normalize_digits(text)):
        prior, current = turns[start-1], turns[start]
        if prior['speaker'] != 'office' or prior.get('interrupted') or current.get('interrupted'):
            break
        gap = current.get('elapsed_seconds', 0) - prior.get('elapsed_seconds', 0)
        if not 0 <= gap <= 5 or list(phone_numbers(prior['text'])):
            break
        tail = normalize_digits(prior['text']).rstrip(' .,:;-')
        named = PRACTICE_OFFER.search(tail)
        if not (named and named.end() == len(tail)) and not re.search(r'(?:\d|number (?:is|at)|(?:clinic|office) at)$', tail, re.I):
            break
        text = prior['text'] + ' ' + text
        start -= 1
    return start, text


def contact_collisions(turns, callback):
    known = next(phone_numbers(callback or ''), None)
    if not known:
        return []
    hits = []
    for i, turn in enumerate(turns):
        if turn['speaker'] != 'office' or turn.get('interrupted'):
            continue
        text = turn['text']
        start, attribution_text = office_readback(turns, i)
        if known not in set(phone_numbers(attribution_text)):
            continue
        context = ({'context_turn': start, 'context_quote': ' '.join(t['text'] for t in turns[start:i])}
                   if start < i else {})
        # Require a positive office-contact assertion, not a callback readback.
        attribution = re.search(
            r'(?:main|clinic|office|billing|front desk).{0,65}(?:phone number|number|contact).{0,80}(?:is|at)|'
            r'(?:reach|contact) (?:the |our )?(?:clinic|office|billing|front desk).{0,30}at|'
            r'you can call.{0,100}(?:billing|follow.up)', attribution_text, re.I)
        named = PRACTICE_OFFER.search(attribution_text)
        if named:
            rest = normalize_digits(attribution_text[named.end():])
            adjacent = re.match(r'[+(\d][\d ().-]*', rest)
            if adjacent and known in set(phone_numbers(adjacent[0])):
                attribution = named
        if not attribution or re.search(r"(?:not|isn't|is not) (?:the |our )?(?:clinic|office|billing)|your (?:callback|phone) number", attribution_text, re.I):
            continue
        hits.append({'turn_index': i, 'exact_text': text, 'number': known, **context})
    return hits


def needs_contact_correction(turns, callback):
    hits = contact_collisions(turns, callback)
    if not hits:
        return False
    # One correction is enough; do not trap a caller in a repeated argument.
    return not any(t['speaker'] == 'patient' and not t.get('interrupted') and re.search(
        r'(?:my|mine|calling from).{0,25}(?:number|phone)|(?:number).{0,25}(?:mine|my)|'
        r'(?:number|line|that) (?:rings|reaches) me\b', t['text'], re.I)
        for t in turns[hits[0]['turn_index'] + 1:])
