import asyncio
from types import SimpleNamespace


def test_close_review_does_not_count_unplayed_generated_words(monkeypatch):
    import json
    from unittest.mock import AsyncMock, MagicMock
    from patient_line_lab import conversation
    decision = conversation.CloseDecision(office_turn=1, unused_relevant_patient_fact='',
        reason='Practical next step', decision='finish', next_step='')
    parse = AsyncMock(return_value=SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(parsed=decision))]))
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(parse=parse)))
    manager = MagicMock()
    manager.__aenter__ = AsyncMock(return_value=client)
    manager.__aexit__ = AsyncMock(return_value=False)
    monkeypatch.setattr(conversation, 'AsyncOpenAI', lambda **kwargs: manager)
    turns = [{'speaker': 'patient', 'text': 'Yes, change my appointment.', 'interrupted': True},
             {'speaker': 'office', 'text': 'Call HR for your plan details.'}]
    asyncio.run(conversation.assess_close(SimpleNamespace(openai_key='test', llm='test', caller=''),
        {'goal': 'Verify coverage', 'finish': 'Practical step', 'behavior': 'No changes'},
        '', turns, 'Next step', 'Goodbye'))
    payload = json.loads(parse.call_args.kwargs['messages'][1]['content'])
    assert payload['conversation'][0] == {'turn': 0, 'speaker': 'patient', 'text': '', 'interrupted': True}
    assert payload['conversation'][1]['text'] == turns[1]['text']


def test_reviewer_can_prevent_hangup_and_allow_a_later_resolved_turn():
    from unittest.mock import AsyncMock, Mock
    from patient_line_lab.conversation import CloseDecision

    async def check():
        evidence = SimpleNamespace(turns=[], event=Mock())
        patient = Patient("test", asyncio.Event(), evidence,
                          objective_context={"goal": "Refill guidance", "behavior": "No bottle available"})
        patient.close_reviewer = AsyncMock(side_effect=[
            CloseDecision(office_turn=0, unused_relevant_patient_fact="", reason="Still waiting",
                          decision="continue", next_step="Ask how long the refill review takes."),
            CloseDecision(office_turn=1, unused_relevant_patient_fact="", reason="Answered",
                          decision="finish", next_step="")])
        ctx = SimpleNamespace(wait_for_playout=AsyncMock(), session=SimpleNamespace(say=AsyncMock()))
        patient.check_turns = [{"speaker": "office", "text": "Please bring the bottle."}]
        result = await patient.finish_call(ctx, "Refill instructions", "Goodbye.")
        assert "refill review" in result and not patient.done.is_set()
        assert "No bottle available" in result and "NOT spoken" in result
        await patient.finish_call(ctx, "Refill instructions", "Goodbye.")
        assert patient.close_reviewer.await_count == 1
        ctx.session.say.assert_not_awaited()
        patient.check_turns.append({"speaker": "office", "text": "Two business days."})
        await patient.finish_call(ctx, "Understood the next step", "Thanks, goodbye.")
        assert patient.done.is_set()
        ctx.session.say.assert_awaited_once()
    asyncio.run(check())

from patient_line_lab.agent import Patient


def test_finish_waits_for_spoken_closing_before_hangup():
    async def check():
        done = asyncio.Event()
        steps = []

        async def prior_playout():
            steps.append("prior_audio_finished")

        async def say(text, *, allow_interruptions):
            assert not done.is_set()
            assert allow_interruptions
            assert text == "No text needed, thank you. Goodbye."
            await asyncio.sleep(0)
            steps.append("closing_audio_finished")

        evidence = SimpleNamespace(turns=[], event=lambda *args, **kwargs: steps.append("conclusion"))
        patient = Patient("test", done, evidence)
        context = SimpleNamespace(wait_for_playout=prior_playout, session=SimpleNamespace(say=say))
        await patient.finish_call(context, "Confirmed", "No text needed, thank you. Goodbye.")
        assert done.is_set()
        assert steps == ["prior_audio_finished", "closing_audio_finished", "conclusion"]

    asyncio.run(check())


def test_already_spoken_goodbye_followed_by_courtesy_is_not_repeated():
    from unittest.mock import AsyncMock, Mock

    async def check():
        turns = [{"speaker": "patient", "text": "No text needed. Goodbye."}]
        evidence = SimpleNamespace(turns=turns, event=Mock())
        patient = Patient("test", asyncio.Event(), evidence)
        await patient.on_user_turn_completed(None, SimpleNamespace(text_content="Have a great day."))
        session = SimpleNamespace(say=AsyncMock())
        ctx = SimpleNamespace(wait_for_playout=AsyncMock(), session=session)
        await asyncio.gather(*(patient.finish_call(ctx, "Moved", "Goodbye.") for _ in range(2)))
        session.say.assert_not_awaited()
        evidence.event.assert_called_once()
        assert patient.done.is_set()
    asyncio.run(check())
