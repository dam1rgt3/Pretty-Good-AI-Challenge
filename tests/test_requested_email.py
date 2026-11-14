from patient_line_lab.campaign import ConversationState, Observation


def replay(rows):
    turns=[{'speaker':'patient' if k=='requirement' else 'office','text':q} for k,field,value,target,q in rows]
    state=ConversationState()
    for i,(kind,field,value,target,quote) in enumerate(rows):
        state.observe(turns,Observation(turn=i,quote=quote,entity='patient_contact',field=field,kind=kind,value=value,target=target))
    return state


def test_requested_email_survives_staff_handoff_and_tracks_repair():
    s=replay([('requirement','requested_email','d.miller@dgxtech.io','patient','Use d.miller@dgxtech.io.'),
              ('readback','requested_email','ad.miller@dgxtech.io','patient','Request includes ad.miller@dgxtech.io.'),
              ('readback','requested_email','d.miller@dgxtech.io','patient','Corrected request includes d.miller@dgxtech.io.')])
    assert [(f.code,f.claim_turn,f.recovery_turn) for f in s.findings]==[('constraint_violation',1,2)]


def test_old_saved_address_and_other_person_not_request_errors():
    s=replay([('requirement','requested_email','new@example.com','patient','Use new@example.com.'),
              ('readback','email','old@example.com','patient','Currently saved old@example.com.'),
              ('readback','requested_email','brother@example.com','brother','Brother requested brother@example.com.')])
    assert not s.findings


def test_correct_requested_readback_does_not_establish_saved_status():
    s=replay([('requirement','requested_email','new@example.com','','Use new@example.com.'),
              ('readback','requested_email','new@example.com','','Requested new@example.com; still pending.')])
    assert not s.findings
    assert not any(e.kind=='completed' for e in s.history)
