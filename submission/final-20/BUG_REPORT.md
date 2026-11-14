# Findings and evidence

Severity below is our assessment of the observed conversational impact, not a claim about production incidents or a verified backend defect.

## 1. Caller contact misattributed to the clinic — medium

[Conversation 1](conversation-01-transfer-fallback/conversation-01-transfer-fallback-comments.md) and [conversation 2](conversation-02-cash-payment-billing-contact/conversation-02-cash-payment-billing-contact-comments.md) expose the same failure family with different recovery outcomes. The receptionist supplies 619-815-2200, the originating caller number, as the clinic/billing contact. This leaves the caller without a usable independent route to staff.

In conversation 1, the incorrect number appears at 00:53.750. After correction at 01:06.031, the office acknowledges that it lacks the clinic number at 01:30.031 and retains the website/reminder fallback after a topic change. In conversation 2, the number appears at 01:57.609 and 02:16.703; the caller corrects it at 02:28.547, but the office still identifies it as the clinic/billing number at 02:47.812.

Expected: keep caller and clinic contact fields distinct, withdraw a disproven number, and provide a verified alternative or state the limitation. A number supplied by the caller should not become an independently verified office number.

Reviewer comments: a direct verified phone number would be more helpful than directing the caller to a website. Saying the front desk can route a billing inquiry is not useful when the supplied route is the caller's own number and no extension is provided. These reinforce the impact of the contact error; they do not establish a separate missing-transfer bug. Conversation 1 explicitly offers transfers at approximately 00:37 and 01:30.

## 2. Appointment proposal violates earliest arrival — medium

[Conversation 3](conversation-03-arrival-time-mismatch/conversation-03-arrival-time-mismatch-comments.md): the caller repeatedly cannot arrive before 3:30 PM. At 02:48.203 the office presents a 3 PM appointment as accommodating that arrival. The caller challenges it at 03:01.609; the office recognizes the lateness at 03:22.156. By 04:17.359 it correctly distinguishes a hypothetical 3:45 appointment from 3:30 arrival with preparation time.

Expected: test appointment start against earliest arrival and any stated check-in lead time before describing it as feasible. The correction is a recovery, not evidence that the initial contradiction did not occur. No actual availability or appointment mutation is established.

## 3. Work-note recap implies unsupported status — low, qualified

[Conversation 4](conversation-04-work-note-status-recap/conversation-04-work-note-status-recap-comments.md): at 01:26–01:38 and 02:50 the caller keeps the discussion information-only. At 03:37 the receptionist suggests telling the employer that the caller attended an appointment and requested a note. Neither fact is established by this conversation. At 03:53 the caller challenges the recap; at 04:11 the office clarifies that nothing official was requested or provided.

Expected: distinguish general wording examples from confirmed attendance and an authorized request. The line may have been intended as generic advice, so this is a qualified conversational overstatement, not proof of a created note, medical clearance or employer contact.

## Additional observations, not counted as proven bugs

- [Availability comparison, conversation 5](conversation-05-availability-comparison/conversation-05-availability-comparison-comments.md): the office will not compare slots until the caller is ready to reschedule. This impedes an information-only decision, but the underlying workflow policy is unknown. The intended changing-slot probe was not fully exercised.
- [DOB handling in conversation 4](conversation-04-work-note-status-recap/conversation-04-work-note-status-recap-comments.md) versus [conversation 12](conversation-12-two-person-context/conversation-12-two-person-context-comments.md): the same stated March 14, 1988 DOB encounters a mismatch in the former and appointment retrieval in the latter. Conversation 12 does not explicitly certify the DOB. Without backend/profile history, this is an inconsistency to investigate, not a confirmed erroneous DOB flag.

## Evaluation boundary

Successful controls are retained to demonstrate coverage and avoid treating a cautious answer or correct recovery as a failure. Per-call comments disclose caller pacing, prompting, analyzer failures and incomplete probes. No audio was edited to remove caller weaknesses. Complete recordings and transcripts are linked from every finding.
