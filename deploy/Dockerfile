FROM golang:1.24.1-bookworm AS gateway
WORKDIR /src/gateway
COPY gateway/ ./
RUN go build -o /gateway ./cmd/gateway
FROM debian:bookworm-slim AS engine
RUN apt-get update && apt-get install -y --no-install-recommends cmake g++ python3 ca-certificates && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY dependencies.json ./
COPY scripts/fetch-deps.py scripts/fetch-deps.py
RUN python3 scripts/fetch-deps.py
COPY engine/ engine/
RUN cmake -S engine -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j 2 && ctest --test-dir build
FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends libstdc++6 ca-certificates && rm -rf /var/lib/apt/lists/*
COPY --from=engine /src/build/worker /usr/local/bin/worker
COPY --from=gateway /gateway /usr/local/bin/gateway
USER 65534:65534
CMD ["worker", "--bind", "0.0.0.0"]
