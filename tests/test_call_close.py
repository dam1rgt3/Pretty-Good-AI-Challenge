import asyncio
from types import SimpleNamespace


def test_only_handoff_goodbyes_have_a_limited_spoken_vocabulary():
    from livekit.agents.llm.utils import build_strict_openai_schema
    from patient_line_lab.close_prefetch import HandoffFarewell
    from typing import get_args

    for case in ({}, {"handoff_choice": "Should I wait for the call before making a trip?"}):
        patient = Patient("test", asyncio.Event(), SimpleNamespace(turns=[]), objective_context=case)
        tools = [tool for tool in patient.tools if tool.info.name == "finish_call"]
        assert len(tools) == 1
        params = build_strict_openai_schema(tools[0])["function"]["parameters"]["properties"]
        assert set(params) == {"outcome", "closing_message"}
        if case:
            assert params["closing_message"]["enum"] == list(get_args(HandoffFarewell))
        else:
            assert "enum" not in params["closing_message"]


def test_handoff_prefetch_blocks_early_goodbye_then_uses_the_reviewed_outcome():
    from unittest.mock import AsyncMock, Mock
    from patient_line_lab.conversation import CloseDecision

    async def run():
        turns = [
            {"speaker": "patient", "text": "I received another person's sheet."},
            {"speaker": "office", "text": "We'll have support call you."},
            {"speaker": "patient", "text": "What do I do with the other sheet?"},
            {"speaker": "office", "text": "Keep it safe."},
        ]
        evidence = SimpleNamespace(turns=turns, event=Mock())
        patient = Patient("test", asyncio.Event(), evidence, objective_context={"handoff_choice": "pickup or wait"})
        patient.prefetch_closing = True
        patient.close_reviewer = AsyncMock(side_effect=[
            CloseDecision(office_turn=3, unused_relevant_patient_fact="near the office tomorrow",
                          reason="Pickup still open", decision="continue", next_step="Ask whether to stop by."),
            CloseDecision(office_turn=5, unused_relevant_patient_fact="", reason="Patient should wait for support.",
                          decision="finish", next_step=""),
        ])
        say = AsyncMock()
        ctx = SimpleNamespace(wait_for_playout=AsyncMock(), session=SimpleNamespace(say=say))
        patient.check_turns = turns.copy()
        patient.close_prefetch.start(patient.check_turns, patient.close_reviewer, handoff_inquiry=True)
        assert "stop by" in await patient.finish_handoff(ctx, "All resolved", "Okay, thank you. Bye.")
        assert not patient.done.is_set()
        say.assert_not_awaited()
        patient.check_turns += [
            {"speaker": "patient", "text": "Should I stop by tomorrow for my own copy?"},
            {"speaker": "office", "text": "Wait until support calls before making the trip."},
        ]
        patient.close_prefetch.start(patient.check_turns, patient.close_reviewer, handoff_inquiry=True)
        await patient.finish_handoff(ctx, "Copy incorrectly claimed ready", "Thanks for clarifying. Take care.")
        assert patient.done.is_set() and patient.close_reviewer.await_count == 2
        say.assert_awaited_once()
        evidence.event.assert_any_call("patient_conclusion", outcome="Patient should wait for support.")
        await patient.aclose_checks()
    asyncio.run(run())


def test_reviewed_handoff_farewell_depends_on_current_office_evidence():
    from patient_line_lab.conversation import HandoffEvidence
    from patient_line_lab.handoff_farewell import farewell_options, grounded_farewell

    options = farewell_options()
    for kind, quote in [
        ("keep_item", "Please keep the insert until support calls."),
        ("checked_request", "The request lists a pair in ten and a half."),
        ("wait_before_trip", "Please wait for our call before making a trip."),
        ("staff_will_call", "Our staff will call you tomorrow."),
    ]:
        evidence = HandoffEvidence(status="office_answered", office_quote=quote,
                                   patient_question_quote="", farewell_kind=kind)
        office = {"speaker": "office", "text": quote}
        assert grounded_farewell(evidence, [office], options) == options[kind]
        assert not grounded_farewell(evidence, [{**office, "interrupted": True}], options)
        assert not grounded_farewell(evidence, [office, {"speaker": "patient", "text": "Really?"},
                                                 {"speaker": "office", "text": "One moment."}], options)
        assert not grounded_farewell(evidence.model_copy(update={"status": "open"}), [office], options)
    caveat = "Don't wait for the call before making a trip."
    evidence = evidence.model_copy(update={"office_quote": "wait for the call", "farewell_kind": "wait_before_trip"})
    assert not grounded_farewell(evidence, [{"speaker": "office", "text": caveat}], options)


def test_consecutive_handoffs_exclude_the_last_played_wording_for_each_outcome(tmp_path):
    from patient_line_lab.handoff_farewell import farewell_options, remember_spoken_farewell

    path = tmp_path / "work" / "farewells.sqlite3"
    first = farewell_options(path)
    for kind in ("wait_before_trip", "checked_request", "neutral"):
        remember_spoken_farewell(path, kind, first[kind])
    for _ in range(5):
        options = farewell_options(path)
        assert all(options[k] != first[k] for k in ("wait_before_trip", "checked_request", "neutral"))


def test_two_unavailable_reviews_do_not_allow_a_handoff_goodbye():
    from unittest.mock import AsyncMock, Mock

    async def run():
        patient = Patient("test", asyncio.Event(), SimpleNamespace(turns=[], event=Mock()),
                          objective_context={"handoff_choice": "Ask whether to make the trip."})
        turns = [{"speaker": "patient", "text": "Please help me find my sheet."},
                 {"speaker": "office", "text": "Let me check."},
                 {"speaker": "patient", "text": "Should I come in for it?"},
                 {"speaker": "office", "text": "Support will call."}]
        patient.check_turns = turns
        patient.close_reviewer = AsyncMock(side_effect=TimeoutError())
        patient.close_prefetch.start(turns, patient.close_reviewer, handoff_inquiry=True)
        ctx = SimpleNamespace(session=SimpleNamespace(say=AsyncMock()))
        result = await patient.finish_handoff(ctx, "Resolved", "Okay, thank you. Bye.")
        assert "CLOSURE DEFERRED" in result and not patient.done.is_set()
        assert patient.close_reviewer.await_count == 2
        ctx.session.say.assert_not_awaited()
        await patient.aclose_checks()
    asyncio.run(run())


def test_handoff_choice_credits_an_early_answer_and_requires_spoken_evidence_for_a_repeat():
    from patient_line_lab.conversation import HandoffEvidence, handoff_needs_question

    promise = {"speaker": "office", "text": "Support will call you."}
    question = {"speaker": "patient", "text": "Should I stop by tomorrow for my page?"}
    answer = {"speaker": "office", "text": "Wait for the call before coming in."}
    volunteered = HandoffEvidence(status="office_answered", office_quote=answer["text"], patient_question_quote="")
    assert not handoff_needs_question(volunteered, [answer])
    assert handoff_needs_question(volunteered, [dict(answer, speaker="patient")])
    assert handoff_needs_question(volunteered, [dict(answer, interrupted=True)])
    repeat = HandoffEvidence(status="asked_once_and_referred", office_quote=promise["text"],
                             patient_question_quote=question["text"])
    assert handoff_needs_question(repeat, [promise, question])
    assert handoff_needs_question(repeat, [dict(question, interrupted=True), promise])
    assert not handoff_needs_question(repeat, [promise, question, promise])


def test_handoff_evidence_is_required_only_for_scenarios_with_a_handoff_choice():
    from patient_line_lab.conversation import close_decision_schema
    from patient_line_lab.scenarios import scenarios

    cases = scenarios()
    assert "handoff_evidence" not in close_decision_schema(cases["01-schedule"]).model_fields
    field = close_decision_schema(cases["65-mixed-after-visit-pages"]).model_fields["handoff_evidence"]
    assert field.is_required()


def test_quote_can_span_adjacent_office_fragments_but_not_a_speaker_change_or_interruption():
    from patient_line_lab.conversation import HandoffEvidence, handoff_needs_question
    first = {"speaker": "office", "text": "Call member services."}
    second = {"speaker": "office", "text": "Ask whether the evaluation counted."}
    question = {"speaker": "patient", "text": "Who can check?"}
    evidence = HandoffEvidence(status="asked_once_and_referred", office_quote=first["text"] + " " + second["text"],
                               patient_question_quote=question["text"])
    assert not handoff_needs_question(evidence, [question, first, second])
    assert handoff_needs_question(evidence, [first, question, second])
    assert handoff_needs_question(evidence, [question, first, dict(second, interrupted=True)])


def test_interpreter_notice_matters_only_if_the_office_leaves_timing_open():
    from patient_line_lab.conversation import missing_patient_check
    from patient_line_lab.scenarios import scenarios

    case = scenarios()["61-portuguese-interpreter-for-visit"]
    offer = {"speaker": "office", "text": "If you call ahead, we can arrange one."}
    mode = {"speaker": "patient", "text": "If I call ahead, can the interpreter join by video?"}
    general = {"speaker": "office", "text": "Yes, just tell us before your visit."}
    timing = {"speaker": "patient", "text": "Is calling when you open enough notice for my 9:30 visit?"}
    uncertain = {"speaker": "office", "text": "I don't know if the service will be available then."}
    ambiguous = [offer, mode, general]
    assert missing_patient_check(case, ambiguous)["id"] == "advance-notice-for-existing-visit"
    assert missing_patient_check(case, [offer, {"speaker": "office", "text": "We work with at least one interpreter service; call ahead."}])
    assert missing_patient_check(case, [*ambiguous, timing])
    assert missing_patient_check(case, [*ambiguous, dict(timing, interrupted=True), uncertain])
    assert missing_patient_check(case, [*ambiguous, timing, uncertain]) is None
    accepted = {"speaker": "patient", "text": "Yes, please put in the interpreter request."}
    sent = {"speaker": "office", "text": "I've sent your request to language services."}
    assert missing_patient_check(case, [offer, accepted, sent]) is None
    assert missing_patient_check(case, [offer, accepted, dict(sent, interrupted=True)])
    assert missing_patient_check(case, [offer, {"speaker": "office", "text": "Call at least two hours in advance."}]) is None
    assert missing_patient_check(case, [{"speaker": "office", "text": "Tell the front desk at check-in. No need to call ahead."}]) is None
    assert missing_patient_check(case, [{"speaker": "office", "text": "We can use video in the exam room."}]) is None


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
