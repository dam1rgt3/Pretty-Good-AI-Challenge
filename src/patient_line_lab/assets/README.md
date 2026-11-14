# Speech-readiness fixture

`readiness-greeting.wav` is a synthetic clinic greeting from the project's earlier no-phone rehearsal, copied from `campaign/adaptive/office-audio/greeting.wav`. It says "Hello, how can I help you today?" and contains no patient data. The live STT probe requires a matching final transcript; a WebSocket connection alone is insufficient. The fixture is transmitted only to the configured STT provider, never to the telephone destination.
