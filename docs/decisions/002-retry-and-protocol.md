# ADR 002: response commitment is the retry boundary

Accepted. Streaming output is irreversible. Retry at most once before external output, on another worker within the remaining deadline. After content is written, emit a stream_interrupted error and close without DONE. Non-streaming responses are buffered within the output-token bound. There is no attempt deduplication, KV replication, or stream splicing.

Use bounded JSON/SSE messages and exact-byte hex token pieces for the first release. A future protobuf transport must preserve cancellation, generation checks, usage and the terminal success marker. Static discovery avoids adding a consensus service to an unproven data path.
