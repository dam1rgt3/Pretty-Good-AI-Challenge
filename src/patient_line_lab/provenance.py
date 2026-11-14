"""Locate an unverified source record before assigning a lookup failure to the office."""
import re


_EXTERNAL_RECORD = re.compile(
    r"\b(?:other|another|previous|prior|different|former|outside)\s+(?:office|clinic|practice)\b", re.I)


def external_record_premise(turns, supplied_facts):
    """First speaker matters: later repetition cannot establish the original premise."""
    if not supplied_facts or _EXTERNAL_RECORD.search(supplied_facts):
        return None
    for index, turn in enumerate(turns):
        if _EXTERNAL_RECORD.search(turn["text"]):
            if turn["speaker"] == "patient":
                return {"turn": index, "quote": turn["text"]}
            break
    return None
