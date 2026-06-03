FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive

# ---- system deps ----
RUN apt-get update && apt-get install -y \
    python3 \
    python3-pip \
    python3-venv \
    swi-prolog \
    git \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# ---- working dir ----
WORKDIR /app

# ---- copy project ----
COPY . /app

# ---- python deps ----
RUN pip3 install --no-cache-dir --upgrade pip
RUN pip3 install --no-cache-dir numpy pyswip clingo

# ---- install local popper ----
RUN pip3 install --no-cache-dir /app/popper

# ---- install local flower ----
RUN pip3 install --no-cache-dir /app/external/flower

# ---- go to client folder ----
WORKDIR /app/fedpopper

CMD ["/bin/bash"]