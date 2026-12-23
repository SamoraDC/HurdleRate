# syntax=docker/dockerfile:1
#
# orpflow-live: the paper-trading service. One binary, no supervisor. It runs as PID 1, so
# SIGTERM reaches the process that persists state on shutdown.

# ---------------------------------------------------------------------------
# Build stage
# ---------------------------------------------------------------------------
FROM rust:1.97.0-slim-bookworm AS builder
WORKDIR /src

# Manifests first, with empty stub sources. Cargo then compiles every dependency in its own
# layer, which is reused as long as the manifests and Cargo.lock do not change.
COPY Cargo.toml Cargo.lock ./
COPY crates/core/Cargo.toml crates/core/
COPY crates/live/Cargo.toml crates/live/
COPY crates/py/Cargo.toml crates/py/
RUN mkdir -p crates/core/src crates/core/benches crates/live/src crates/py/src \
    && touch crates/core/src/lib.rs crates/py/src/lib.rs crates/core/benches/hot_path.rs \
    && echo 'fn main() {}' > crates/live/src/main.rs \
    && cargo build --release --locked -p orpflow-live

# Real sources. The touch matters: cargo decides freshness from mtimes, and the copied files
# can be older than the stub artifacts, which would otherwise leave the stub binary in place.
COPY crates ./crates
RUN find crates -name '*.rs' -exec touch {} + \
    && cargo build --release --locked -p orpflow-live

# ---------------------------------------------------------------------------
# Runtime stage
# ---------------------------------------------------------------------------
FROM debian:bookworm-slim AS runtime

# Package versions are not pinned: the base image is one fixed Debian release, and pins
# break on its security updates.
# hadolint ignore=DL3008
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system --gid 10001 orpflow \
    && useradd --system --uid 10001 --gid orpflow --home-dir /nonexistent \
       --no-create-home --shell /usr/sbin/nologin orpflow

WORKDIR /app
COPY --from=builder /src/target/release/orpflow-live /usr/local/bin/orpflow-live
COPY config ./config
COPY deploy/entrypoint.sh /usr/local/bin/entrypoint.sh

ENV CONFIG=/app/config/live.toml \
    DATA_DIR=/data \
    PORT=8000 \
    RUST_LOG=info

# Starts as root only to take ownership of the mounted disk; see deploy/entrypoint.sh.
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD ["/usr/local/bin/orpflow-live", "healthcheck"]

ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
