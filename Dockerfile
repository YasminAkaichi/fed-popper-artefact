FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONPATH="/app:/app/popper-core"

RUN apt-get update && apt-get install -y \
    python3 \
    python3-pip \
    python3-venv \
    git \
    build-essential \
    software-properties-common \
    && add-apt-repository ppa:swi-prolog/stable \
    && apt-get update \
    && apt-get install -y swi-prolog \
    && rm -rf /var/lib/apt/lists/*

RUN pip3 install --no-cache-dir clingo

WORKDIR /app

COPY . /app

RUN test -f /app/external/flower/pyproject.toml

RUN pip3 install --no-cache-dir -e /app/external/flower

RUN pip3 install --no-cache-dir -r requirements.txt \
    && pip3 install --no-cache-dir pyswip pandas numpy matplotlib jupyter

CMD ["/bin/bash"]