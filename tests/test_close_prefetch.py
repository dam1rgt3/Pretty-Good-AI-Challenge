import asyncio
from unittest.mock import AsyncMock
from patient_line_lab.close_prefetch import ClosePrefetch, NEUTRAL_GOODBYE

def test_same_snapshot_reuses_rejection_not_only_approval():
    async def run():
        cache=ClosePrefetch(); turns=[{'speaker':'office','text':'Anything else?'}]
        rejection=object(); review=AsyncMock(return_value=rejection)
        cache.start(turns,review);await asyncio.sleep(0)
        assert await cache.get(turns,NEUTRAL_GOODBYE) is rejection
        review.assert_awaited_once();await cache.aclose()
    asyncio.run(run())

def test_changed_facts_or_factual_goodbye_never_reuses_approval():
    async def run():
        cache=ClosePrefetch(); turns=[{'speaker':'office','text':'Anything else?'}]
        review=AsyncMock(return_value='finish');cache.start(turns,review);await asyncio.sleep(0)
        assert await cache.get(turns,'My prescription is approved. Goodbye.') is None
        assert await cache.get(turns+[{'speaker':'office','text':'Wait, it was not saved.'}],NEUTRAL_GOODBYE) is None
        cache.invalidate();assert await cache.get(turns,NEUTRAL_GOODBYE) is None
        await cache.aclose()
    asyncio.run(run())

def test_interruption_cancels_pending_prefetch():
    async def run():
        cache=ClosePrefetch();gate=asyncio.Event()
        async def review(*args):await gate.wait();return 'finish'
        t=[{'speaker':'office','text':'Anything else?'}]
        cache.start(t,review);await asyncio.sleep(0);task=cache.task
        cache.invalidate();await cache.aclose()
        assert task.cancelled();assert await cache.get(t,NEUTRAL_GOODBYE) is None
    asyncio.run(run())


def test_handoff_checks_exact_reply_concurrently_and_accepts_only_courtesy():
    async def run():
        cache = ClosePrefetch()
        turns = [
            {"speaker": "patient", "text": "I received one size twelve."},
            {"speaker": "office", "text": "We've noted the problem."},
            {"speaker": "patient", "text": "Did the note ask for both inserts in ten and a half?"},
            {"speaker": "office", "text": "Yes, it specifies the full pair in ten and a half."},
        ]
        for result in ("continue", "finish"):
            review = AsyncMock(return_value=result)
            cache.start(turns, review, handoff_inquiry=True)
            await asyncio.sleep(0)
            review.assert_awaited_once()
            assert await cache.get(turns, "Got it. Thanks for your help.") == result
            assert await cache.get(turns, "Thanks for clarifying. Take care.") == result
            for unreviewed in ("My replacement has shipped. Thanks!", "Yes, please order it. Bye.",
                               "You saved it, right?", "Thank you?"):
                assert await cache.get(turns, unreviewed) is None
            correction = {"speaker": "office", "text": "Actually the note only says one size twelve."}
            assert await cache.get([*turns, correction], "Thanks, bye.") is None
            cache.invalidate()
            assert await cache.get(turns, "Thanks, bye.") is None
        offer = [*turns, {"speaker": "office", "text": "Should I send you another insert?"}]
        cache.start(offer, review, handoff_inquiry=True)
        assert await cache.get(offer, "Will do. Thanks, bye.") is None
        await cache.aclose()
    asyncio.run(run())

def test_prefetch_unavailable_is_not_approval_and_unrelated_turn_skipped():
    async def run():
        cache=ClosePrefetch();review=AsyncMock(side_effect=RuntimeError('offline'))
        t=[{'speaker':'office','text':'Anything else?'}]
        cache.start(t,review);assert await cache.get(t,NEUTRAL_GOODBYE) is None
        cache.start([{'speaker':'office','text':'What is your date of birth?'}],review)
        assert cache.key is None;review.assert_awaited_once();await cache.aclose()
    asyncio.run(run())


def test_slow_handoff_review_retries_concurrently_and_preserves_rejection():
    async def run():
        cache = ClosePrefetch()
        cache.HEDGE_AFTER = 0
        attempts, cancelled = [], asyncio.Event()
        async def review(*args):
            attempts.append(args)
            if len(attempts) == 1:
                try:
                    await asyncio.Event().wait()
                finally:
                    cancelled.set()
            return "continue"
        turns = [{"speaker": "patient", "text": "Where is my page?"},
                 {"speaker": "office", "text": "I'll check."},
                 {"speaker": "patient", "text": "Should I come in?"},
                 {"speaker": "office", "text": "Give me a moment."}]
        cache.start(turns, review, handoff_inquiry=True)
        assert await cache.get(turns, NEUTRAL_GOODBYE) == "continue"
        assert len(attempts) == 2 and attempts[0] == attempts[1]
        assert cancelled.is_set()
        await cache.aclose()
    asyncio.run(run())


def test_availability_review_accepts_only_the_same_snapshot_and_speech_act():
    async def run():
        turns = [
            {"speaker": "patient", "text": "My ride can't get me there before 3:30."},
            {"speaker": "office", "text": "A 3:45 visit with 3:30 check-in."},
            {"speaker": "office", "text": "Would that timing work?"},
        ]
        review = AsyncMock(return_value="review result")
        cache = ClosePrefetch()
        cache.start(turns, review)
        assert cache.key is None
        cache.start(turns, review, timing_inquiry=True)
        assert await cache.get(turns, "Yes, that timing works for me. Thank you. Bye!") == "review result"
        assert await cache.get(turns, "That timing works for my ride. Thanks!") == "review result"
        assert await cache.get(turns, "I can make that check-in. Bye!") == "review result"
        reviewed_turns, outcome, reviewed_goodbye = review.await_args.args
        assert reviewed_turns == turns and "without booking" in outcome and "works" in reviewed_goodbye
        for text in ("That works, book it. Thanks.", "That works at 4:30. Bye!",
                     "That works if I can be late. Bye.", "That works?", "That works.", "Is it saved? Goodbye."):
            assert await cache.get(turns, text) is None
        correction = {"speaker": "office", "text": "Sorry, the check-in is actually 3:15."}
        assert await cache.get([*turns, correction], reviewed_goodbye) is None
        cache.invalidate()
        assert await cache.get(turns, reviewed_goodbye) is None
        await cache.aclose()
    asyncio.run(run())


def test_timing_review_excludes_booking_question_and_interrupted_offer():
    async def run():
        review = AsyncMock()
        cache = ClosePrefetch()
        for offer in (
            [{"speaker": "office", "text": "Check-in is 3:30. Shall I book it?"}],
            [{"speaker": "office", "text": "Check-in is at 3:30.", "interrupted": True},
             {"speaker": "office", "text": "Would that work?"}],
        ):
            cache.start(offer, review, timing_inquiry=True)
            assert cache.key is None
        review.assert_not_called()
        await cache.aclose()
    asyncio.run(run())
