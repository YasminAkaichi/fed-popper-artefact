# FedPopper

FedPopper is a federated extension of the Popper Inductive Logic Programming (ILP) system implemented using the Flower federated learning framework. It distributes hypothesis evaluation across multiple clients while preserving Popper's original generate–test–constrain learning procedure.

Unlike traditional federated learning systems that exchange model parameters or gradients, FedPopper exchanges symbolic evaluation outcomes. Flower provides the underlying federated communication infrastructure, allowing the server to coordinate hypothesis evaluation across distributed clients. The server generates candidate hypotheses and manages the global search process, while clients evaluate hypotheses on their local datasets and return symbolic feedback used for global constraint construction.

---

## Repository Overview

```bash
fed-popper-artefact/
├── Dockerfile                  # Reproducible execution environment
├── README.md
├── requirements.txt
│
├── popper-core/                # Modified Popper engine
│
├── external/
│   └── flower/                 # Embedded Flower framework
│
└── fedpopper/
    ├── server.py               # Federated server
    ├── cli1.py ... cli10.py    # Federated clients
    ├── datasets/               # IID dataset partitions
    ├── non-iid-data/           # Non-IID dataset partitions
    └── fedpopper_server_logs/  # Execution logs
```

---

## Recommended Execution: Docker

To guarantee platform-independent reproducibility, FedPopper is distributed with a Docker configuration that encapsulates:

- Python ≥ 3.10
- SWI-Prolog ≥ 9.2.0
- Clingo ≥ 5.6.2
- Flower v1.9.0
- Popper v1.1.0
Python dependencies:
- NumPy
- PySWIP
- PySAT
- Bitarray
- Setuptools

No manual installation of symbolic reasoning tools is required.

---

## Running with Docker (Recommended)

### 1. Clone the Repository

```bash
git clone https://github.com/YasminAkaichi/fed-popper-artefact.git
cd fed-popper-artefact
```

### 2. Build the Docker Image

```bash
docker build -t fedpopper-artifact .
```

This step installs all dependencies and prepares a fully configured execution environment.

### 3. Launch the Container

```bash
docker run -it --name fedpopper fedpopper-artifact
```

You are now inside the reproducible environment.

### 4. Verify the Installation

```bash
python3 --version
swipl --version
clingo --version

python3 -c "import flwr"
python3 -c "import popper"
```

All commands should execute successfully.

---

## Running FedPopper

### Step 1: Start the Server

Open a terminal inside the running container:

```bash
docker exec -it fedpopper bash
```

Launch the server:

```bash
cd fedpopper
python3 server.py
```

The server is responsible for:

- Generating candidate hypotheses using Popper
- Broadcasting hypotheses to clients through Flower
- Aggregating symbolic evaluation outcomes
- Constructing global constraints
- Driving the federated search process

### Step 2: Launch the Clients

Open additional terminals and execute:

```bash
docker exec -it fedpopper bash
cd fedpopper
python3 cli1.py
```

```bash
docker exec -it fedpopper bash
cd fedpopper
python3 cli2.py
```

```bash
docker exec -it fedpopper bash
cd fedpopper
python3 cli3.py
```

Additional clients can be launched using:

```bash
python3 cli4.py
...
python3 cli10.py
```

Each client evaluates hypotheses locally and returns symbolic outcomes without sharing examples, background knowledge, or learned models.

---

## Dataset Structure

The repository contains both IID and Non-IID partitions used in the experimental evaluation.

```bash
fedpopper/
├── datasets/        # IID partitions
└── non-iid-data/    # Non-IID partitions
```

Supported benchmark datasets include:

- Trains
- Trains1
- Trains2
- Trains3
- Zendo1
- Sorted

Each client accesses only its local partition.

No raw examples are exchanged during learning.

---

## Running Without Docker (Optional)

Requirements:

```bash
Python >= 3.10
SWI-Prolog >= 9.2.0
Clingo >= 5.6.2
```

Check installation:

```bash
swipl --version
clingo --version
```

Install dependencies:

```bash
pip install -r requirements.txt
pip install -e ./external/flower
```

Then follow the same execution steps described above.

---

## How FedPopper Works

FedPopper preserves Popper's original generate–test–constrain paradigm while distributing hypothesis evaluation.

1. The server generates a candidate hypothesis using Popper.
2. The hypothesis is broadcast to all clients through Flower.
3. Each client evaluates the hypothesis on its local dataset.
4. Clients return symbolic coverage information and scores.
5. The server aggregates local outcomes into a global outcome.
6. Global constraints are constructed and added to Popper's search.
7. The process repeats until a globally valid hypothesis is found.

This approach enables federated ILP while preserving data locality and the learning-from-failures semantics of Popper.

---

## Minimal Execution Checklist

If execution fails, verify:

```bash
python3 -c "import flwr"
python3 -c "import popper"

swipl --version
clingo --version
```

All commands must execute successfully before launching the server and clients.

---

## Research Context

FedPopper explores how Inductive Logic Programming can be adapted to federated environments by distributing hypothesis evaluation while maintaining the symbolic reasoning and constraint-learning mechanisms of Popper.

The framework provides a privacy-preserving alternative to centralized ILP and serves as a first step toward Federated Inductive Logic Programming.

