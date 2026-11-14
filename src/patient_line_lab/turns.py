"""Shared production/rehearsal turn policy for isolated office audio."""
from livekit.agents import inference


def turn_handling():
    return {
        'turn_detection':inference.TurnDetector(version='v1',local_fallback=False),
        'endpointing':{'mode':'fixed','min_delay':.7,'max_delay':2.5},
        'interruption':{'mode':'vad','min_duration':.35,'min_words':0,
                        'discard_audio_if_uninterruptible':False,'resume_false_interruption':True},
        'preemptive_generation':{'enabled':False},
    }
