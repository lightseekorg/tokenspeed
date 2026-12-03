ARG BASE_IMAGE
FROM ${BASE_IMAGE}

# Match TokenSpeed's ROCm CI build prerequisites. GPU libraries stay in the base.
USER root
RUN apt-get update && apt-get install -y --no-install-recommends \
        libssl-dev libnuma1 pkg-config openmpi-bin libopenmpi-dev && \
    rm -rf /var/lib/apt/lists/*
