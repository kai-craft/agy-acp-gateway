FROM rust:bookworm AS builder

WORKDIR /build
COPY Cargo.toml ./
RUN mkdir -p src && echo "fn main() {}" > src/main.rs && cargo build --release && rm -rf src

COPY src ./src
RUN touch src/main.rs && cargo build --release

FROM debian:bookworm-slim

ARG HOST_UID=1001
ARG HOST_GID=1001

RUN apt-get update && apt-get install -y --no-install-recommends \
      curl \
      git \
      ca-certificates \
      bash \
    && rm -rf /var/lib/apt/lists/*

# Keep UID/GID 1001 and HOME=/home/node to match existing bind mounts seamlessly
RUN groupadd -o -g "${HOST_GID}" node \
    && useradd -o -u "${HOST_UID}" -g "${HOST_GID}" -d /home/node -m -s /bin/bash node \
    && mkdir -p /app /home/node/.local/bin /home/node/.gemini /home/node/.agy-pool \
    && chown -R "${HOST_UID}:${HOST_GID}" /app /home/node

USER node
ENV HOME=/home/node
ENV PATH="/home/node/.local/bin:${PATH}"

ARG AGY_CACHE_BUST=1
RUN curl -fsSL https://antigravity.google/cli/install.sh | bash \
    && agy --version

WORKDIR /app
COPY --from=builder /build/target/release/agy-acp-gateway /usr/local/bin/agy-acp-gateway

EXPOSE 8787

CMD ["/usr/local/bin/agy-acp-gateway"]
