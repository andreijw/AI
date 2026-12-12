"""What libvosk 0.3.45 returns, copied verbatim from the probe on the Jetson Orin Nano (2026-12-11,
vosk-model-small-en-us-0.15, the grammar of ``intents.VOCABULARY`` plus ``[unk]``, ``SetWords(True)``).

libvosk pretty-prints its JSON, with six-decimal floats, but a second ``FinalResult`` on a flushed
recogniser returns the compact ``{"text": ""}``: the adapter parses, never compares strings. A partial
holds only ``partial`` (the adapter does not ask for partial words); a final holds ``result`` only
when its text is not empty.
"""

# Every chunk before speech, and the chunk right after a final.
PARTIAL_EMPTY = '{\n  "partial" : ""\n}'
# The probe heard no non-empty partial "stop" (the final came first); this is the same shape with the
# word in it, as the white-noise probe's partial "halt" was.
PARTIAL_STOP = '{\n  "partial" : "stop"\n}'
PARTIAL_ROBOT = '{\n  "partial" : "robot"\n}'

# Result after AcceptWaveform() == 1, chunk 115 of flite_kal16_robot_forward.
RESULT_ROBOT_FORWARD = '{\n  "result" : [{\n      "conf" : 1.000000,\n      "end" : 0.960000,\n      "start" : 0.450000,\n      "word" : "robot"\n    }, {\n      "conf" : 1.000000,\n      "end" : 1.440000,\n      "start" : 0.960000,\n      "word" : "forward"\n    }],\n  "text" : "robot forward"\n}'
# Chunk 115 of espeak_robot_lights_on: one word at 0.913914.
RESULT_LIGHTS_ON = '{\n  "result" : [{\n      "conf" : 1.000000,\n      "end" : 0.900000,\n      "start" : 0.450000,\n      "word" : "robot"\n    }, {\n      "conf" : 1.000000,\n      "end" : 1.252252,\n      "start" : 0.900000,\n      "word" : "lights"\n    }, {\n      "conf" : 0.913914,\n      "end" : 1.590000,\n      "start" : 1.260000,\n      "word" : "on"\n    }],\n  "text" : "robot lights on"\n}'
# Chunk 91 of flite_kal16_stop.
RESULT_STOP = '{\n  "result" : [{\n      "conf" : 1.000000,\n      "end" : 0.960000,\n      "start" : 0.450000,\n      "word" : "stop"\n    }],\n  "text" : "stop"\n}'
# "hello there" misheard as commands, chunk 103 of flite_kal16_hello_there: min conf 0.528596.
RESULT_HALT_GO_THE = '{\n  "result" : [{\n      "conf" : 0.528596,\n      "end" : 0.627835,\n      "start" : 0.480000,\n      "word" : "halt"\n    }, {\n      "conf" : 1.000000,\n      "end" : 0.870000,\n      "start" : 0.627835,\n      "word" : "go"\n    }, {\n      "conf" : 1.000000,\n      "end" : 1.230000,\n      "start" : 0.870000,\n      "word" : "the"\n    }],\n  "text" : "halt go the"\n}'
# The second utterance of two_utterances_kal16_stop_then_robot_forward, chunk 247: word times count
# from the recogniser's start.
RESULT_ROBOT_FORWARD_LATER = '{\n  "result" : [{\n      "conf" : 1.000000,\n      "end" : 3.840000,\n      "start" : 3.330000,\n      "word" : "robot"\n    }, {\n      "conf" : 1.000000,\n      "end" : 4.290000,\n      "start" : 3.840000,\n      "word" : "forward"\n    }],\n  "text" : "robot forward"\n}'
# An in-stream empty final (silence for 5 s), and FinalResult at the end of a stream already final.
RESULT_EMPTY = '{\n  "text" : ""\n}'
# FinalResult called a second time: compact, different whitespace.
FINAL_EMPTY_COMPACT = '{"text": ""}'
# FinalResult carrying an utterance that never endpointed, flite_slt_hello_there.
FINAL_UNK = '{\n  "result" : [{\n      "conf" : 1.000000,\n      "end" : 1.110000,\n      "start" : 0.480000,\n      "word" : "[unk]"\n    }],\n  "text" : "[unk]"\n}'
# FinalResult of espeak_hello_there: "the [unk]".
FINAL_THE_UNK = '{\n  "result" : [{\n      "conf" : 0.618587,\n      "end" : 0.622535,\n      "start" : 0.510000,\n      "word" : "the"\n    }, {\n      "conf" : 1.000000,\n      "end" : 1.200000,\n      "start" : 0.622535,\n      "word" : "[unk]"\n    }],\n  "text" : "the [unk]"\n}'
