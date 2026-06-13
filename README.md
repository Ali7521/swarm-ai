# Swarm-AI 🐝

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![NumPy](https://img.shields.io/badge/NumPy-Required-green)
![Status](https://img.shields.io/badge/Status-Active-success)

**Swarm-AI** is an offline-first, distributed edge computing Command Line Interface (CLI) tool. It enables a local P2P (Peer-to-Peer) network over Wi-Fi/LAN where one master node can chunk and distribute heavy computational Machine Learning workloads (like Matrix Multiplications) across multiple connected worker nodes.

## Features
- **Zero-Config Node Discovery**: Workers dynamically discover the Master on the local LAN using UDP broadcasting.
- **Resilient Heartbeat**: Built-in ping/pong health checks to gracefully drop dead workers.
- **Massive Data Handling**: Custom 50MB socket buffers to handle massive neural network layers and text blocks.
- **Actual AI Workloads**: Uses `numpy` to perform distributed dot-product tensor calculations natively over pure TCP.

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/yourusername/swarm-ai.git
   cd swarm-ai
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

You can run Swarm-AI on a single machine using two terminals, or across multiple different laptops connected to the same Wi-Fi network!

**1. Start the Master Node:**
```bash
python3 swarm.py --mode master
```

**2. Start Worker Nodes (on the same or different laptops):**
```bash
python3 swarm.py --mode worker
```

**3. Execute Distributed AI:**
Once workers connect, type `start` in the Master terminal and press Enter to instantly distribute the compute load!

---
*Architected and developed as a foundational P2P AI engine.*
