"""Text-only caller selection, independent of the evaluation model."""
from livekit.plugins import openai


def caller_model(cfg):
    return cfg.caller_model or cfg.llm


def build_caller_llm(cfg):
    model = caller_model(cfg)
    if model in ('gpt-6.1-sol', 'gpt-6.2-sol'):
        # Sol function tools require Responses. HTTP streaming is intentional:
        # this is a text model adapter, not a Realtime speech-to-speech session.
        return openai.responses.LLM(model=model, api_key=cfg.openai_key,
                                    reasoning={'effort': 'low'},
                                    use_websocket=False, store=False)
    return openai.LLM(model=model, api_key=cfg.openai_key, reasoning_effort='none')
