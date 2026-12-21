# ADR 001: distinct physical and backend-managed KV

Accepted. llama.cpp owns model KV memory. The adapter may use supported sequence copying/removal but accepts no caller-supplied physical mappings. ReferenceBackend owns a bounded physical block pool and traverses block IDs in attention. These results must never be conflated. Cache-off and replay tests establish correctness, not a custom real-model paging claim.

Pin: e1c548b6be9366e4186d13419877fcdf4cf3e9aa. Inspected include/llama.h and examples/simple/simple.cpp. The public sequence-copy API shares retained states. Legacy batch calls remain available, with deprecation warnings. A decode failure quarantines the context rather than attempting undocumented repair.
