import asyncio
from types import SimpleNamespace

from patient_line_lab.agent import Patient


def test_missing_booking_prompts_specific_recall_only_after_lookup():
    from livekit.agents.llm import ChatContext
    patient = Patient("test", asyncio.Event(), SimpleNamespace(turns=[]))
    patient.prior_visit = "November 9 at 9 AM in Nashville"
    async def check():
        ctx = ChatContext()
        await patient.on_user_turn_completed(ctx, SimpleNamespace(text_content="How can I help?"))
        assert not ctx.items
        await patient.on_user_turn_completed(ctx, SimpleNamespace(
            text_content="You do not have any upcoming appointments scheduled."))
        assert patient.prior_visit in ctx.items[-1].text_content
    asyncio.run(check())


def test_live_hook_flags_then_accepts_corrected_booking():
    turns = [{"speaker": "patient", "text": "I need an appointment next week."}]
    evidence = SimpleNamespace(turns=turns, event=lambda *args, **kwargs: None)
    patient = Patient("test", asyncio.Event(), evidence)

    async def check():
        async def office(text, value, operation, **extra):
            await patient.on_user_turn_completed(None, SimpleNamespace(text_content=text))
            verdict = await patient.check_claim("visit", "appointment_date", operation, text, value, **extra)
            turns.append({"speaker": "office", "text": text})
            return verdict

        result = await office("Friday, November sixth?", "2026-11-06", "offer",
                              patient_quote="next week", patient_value="2026-11-09/2026-11-15",
                              patient_relation="between_dates")
        assert result["status"] == "clarify" and result["prior_quote"] == "next week"
        turns.append({"speaker": "patient", "text": "I meant the week starting November ninth."})
        assert (await office("I booked November sixth.", "2026-11-06", "confirm"))["status"] == "persistent_mismatch"
        assert (await office("Sorry, November tenth.", "2026-11-10", "confirm"))["status"] == "aligned_after_clarification"

    asyncio.run(check())


def test_office_changes_pharmacy_and_patient_authorizes_later_change():
    from patient_line_lab.consistency import ConsistencyEngine
    ledger = ConsistencyEngine()
    turns = []
    def observe(speaker, operation, value, quote=None):
        turns.append({"speaker": speaker, "text": value})
        return ledger.observe(turns, "pharmacy", "refill", operation, "equals",
                              value, len(turns)-1, quote or value)["status"]
    assert observe("office", "state", "Oak") == "no_conflict"
    assert observe("office", "confirm", "Elm", "invented quote") == "insufficient_evidence"
    assert observe("office", "confirm", "Elm") == "clarify"
    assert observe("patient", "require", "Elm") == "patient_fact_recorded"
    assert observe("office", "confirm", "Elm") == "aligned_after_clarification"


def test_flexible_provider_is_not_a_specific_provider_requirement():
    from patient_line_lab.consistency import ConsistencyEngine
    ledger = ConsistencyEngine()
    turns = [{"speaker": "patient", "text": "I'm open to any available provider."}]
    assert ledger.observe(turns, "provider", "visit", "require", "equals", "any", 0,
                          "any available provider")["status"] == "flexible_preference"
    turns.append({"speaker": "office", "text": "How about Dr. Jones?"})
    assert ledger.observe(turns, "provider", "visit", "offer", "equals", "Jones", 1,
                          "Dr. Jones")["status"] == "no_conflict"


def test_rebooking_stage_and_action_semantics():
    from patient_line_lab.consistency import ConsistencyEngine, claim_context
    assert claim_context("appointment_date", "confirm", "You already have a visit booked Friday.") == "existing_booking_readback"
    assert claim_context("requested_action", "confirm", "Would you like me to note it as personal reasons?") == "question_only"
    ledger = ConsistencyEngine()
    turns = [{"speaker": "patient", "text": "Please move my appointment."}]
    assert ledger.observe(turns, "appointment_date", "visit", "require", "between_dates",
                          "2026-11-09/2026-11-15", 0, "move my appointment")["status"] == "date_not_grounded"
    ledger.observe(turns, "requested_action", "visit", "require", "equals", "move existing appointment", 0, "move my appointment")
    turns.append({"speaker": "office", "text": "Your appointment has been moved."})
    assert ledger.observe(turns, "requested_action", "visit", "confirm", "equals", "appointment moved",
                          1, "has been moved")["status"] == "no_conflict"
    turns.append({"speaker": "office", "text": "Your appointment was canceled."})
    assert ledger.observe(turns, "requested_action", "visit", "confirm", "equals", "appointment canceled",
                          2, "was canceled")["status"] == "clarify"
