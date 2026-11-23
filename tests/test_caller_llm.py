from types import SimpleNamespace
from unittest.mock import patch
import pytest
from patient_line_lab.caller_llm import build_caller_llm


@pytest.mark.parametrize("model", ["gpt-6.1-sol", "gpt-6.2-sol"])
def test_sol_uses_text_responses_with_low_reasoning_and_preserves_evaluator(model):
    cfg=SimpleNamespace(caller_model=model,llm='gpt-5.4-mini',openai_key='test-key')
    with patch('patient_line_lab.caller_llm.openai.responses.LLM') as responses, patch('patient_line_lab.caller_llm.openai.LLM') as chat:
        build_caller_llm(cfg)
        responses.assert_called_once_with(model=model,api_key='test-key',reasoning={'effort':'low'},use_websocket=False,store=False)
        chat.assert_not_called()
    assert cfg.llm=='gpt-5.4-mini'


def test_empty_override_preserves_previous_caller():
    cfg=SimpleNamespace(caller_model='',llm='gpt-5.4-mini',openai_key='test-key')
    with patch('patient_line_lab.caller_llm.openai.LLM') as chat:
        build_caller_llm(cfg)
        chat.assert_called_once_with(model='gpt-5.4-mini',api_key='test-key',reasoning_effort='none')
