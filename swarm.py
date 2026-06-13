import argparse
import asyncio
import json
import logging
import socket
import sys
import time

try:
    import numpy as np
except ImportError:
    print("\033[91m[!] Error: 'numpy' is required for Matrix Math. Please install it using: pip install numpy\033[0m")
    sys.exit(1)

# --- ANSI UI Colors ---
C_GREEN = '\033[92m'
C_BLUE = '\033[94m'
C_YELLOW = '\033[93m'
C_RED = '\033[91m'
C_CYAN = '\033[96m'
C_PURPLE = '\033[95m'
C_END = '\033[0m'

# --- Custom Logger ---
logger = logging.getLogger("Swarm-AI")
logger.setLevel(logging.INFO)
handler = logging.StreamHandler(sys.stdout)
handler.setFormatter(logging.Formatter(f'{C_CYAN}[Swarm]{C_END} %(message)s'))
logger.addHandler(handler)

# --- Network Constants ---
BROADCAST_PORT = 50000
TCP_PORT = 50001
HEARTBEAT_INTERVAL = 5
BUFFER_LIMIT = 1024 * 1024 * 50  # 50 MB buffer for heavy ML tensors

# =====================================================================
# MASTER NODE
# =====================================================================
class MasterNode:
    def __init__(self):
        self.workers = {}  
        self.server = None
        self.job_in_progress = False
        self.expected_results = 0
        self.received_results = 0
        self.start_time = 0
        
        # ML Inference Dataset: Generate a Massive Matrix and a Weights Vector
        logger.info(f"{C_YELLOW}Generating 2000x1000 AI Matrix & Weights...{C_END}")
        self.features_matrix = np.random.rand(2000, 1000)
        self.weights_vector = np.random.rand(1000)
        self.final_tensor = []

    async def broadcast_presence(self):
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        message = f"SWARM_MASTER:{TCP_PORT}".encode()
        logger.info(f"{C_BLUE}Master Broadcasting Presence on UDP {BROADCAST_PORT}...{C_END}")
        while True:
            try:
                sock.sendto(message, ('<broadcast>', BROADCAST_PORT))
            except Exception:
                pass
            await asyncio.sleep(2)

    async def handle_worker(self, reader, writer):
        addr = writer.get_extra_info('peername')
        logger.info(f"{C_GREEN}[+] Worker Node Connected: {addr[0]}:{addr[1]}{C_END}")
        self.workers[writer] = time.time()
        asyncio.create_task(self.monitor_worker(writer))

        try:
            while True:
                data = await reader.readline()
                if not data: break
                message = json.loads(data.decode().strip())
                msg_type = message.get("type")
                
                if msg_type == "pong":
                    self.workers[writer] = time.time()
                elif msg_type == "task_result":
                    self.received_results += 1
                    result_array = np.array(message.get('result'))
                    self.final_tensor.extend(result_array)
                    
                    logger.info(f"{C_PURPLE}Received ML Tensor result from {addr[0]} (Shape: {result_array.shape}){C_END}")
                    
                    if self.job_in_progress and self.received_results == self.expected_results:
                        elapsed = time.time() - self.start_time
                        final_np_tensor = np.array(self.final_tensor)
                        logger.info(f"\n{C_GREEN}" + "="*60)
                        logger.info(f" 🚀 ALL WORKERS FINISHED ML INFERENCE!")
                        logger.info(f" 📊 Final Aggregated Tensor Shape: {final_np_tensor.shape}")
                        logger.info(f" ⏱️  Total Compute Time: {elapsed:.3f} seconds")
                        logger.info("="*60 + f"{C_END}\n")
                        self.job_in_progress = False
        except ConnectionResetError:
            pass
        except Exception as e:
            logger.error(f"{C_RED}Error with worker {addr[0]}: {e}{C_END}")
        finally:
            logger.info(f"{C_RED}[-] Worker Node Disconnected: {addr[0]}{C_END}")
            if writer in self.workers: del self.workers[writer]
            writer.close()

    async def monitor_worker(self, writer):
        addr = writer.get_extra_info('peername')
        while writer in self.workers:
            if time.time() - self.workers[writer] > HEARTBEAT_INTERVAL * 2 + 1:
                logger.info(f"{C_RED}Worker {addr[0]} timed out.{C_END}")
                writer.close()
                if writer in self.workers: del self.workers[writer]
                break
            try:
                writer.write((json.dumps({"type": "ping"}) + "\n").encode())
                await writer.drain()
            except Exception:
                break
            await asyncio.sleep(HEARTBEAT_INTERVAL)

    async def distribute_job(self):
        if not self.workers:
            logger.info(f"{C_RED}No workers connected!{C_END}")
            return
        if self.job_in_progress:
            logger.info(f"{C_YELLOW}Job already in progress.{C_END}")
            return

        worker_list = list(self.workers.keys())
        num_workers = len(worker_list)
        
        self.job_in_progress = True
        self.expected_results = num_workers
        self.received_results = 0
        self.final_tensor = []
        self.start_time = time.time()
        
        # Dynamically chunk the rows of the Matrix
        logger.info(f"{C_BLUE}Slicing {self.features_matrix.shape} Matrix across {num_workers} Workers...{C_END}")
        chunks = np.array_split(self.features_matrix, num_workers)
        
        for i, writer in enumerate(worker_list):
            addr = writer.get_extra_info('peername')
            # Send the Matrix chunk AND the Weights Vector
            task_msg = json.dumps({
                "type": "task",
                "task_type": "ML_INFERENCE",
                "matrix_chunk": chunks[i].tolist(),
                "weights": self.weights_vector.tolist()
            }) + "\n"
            try:
                writer.write(task_msg.encode())
                await writer.drain()
                logger.info(f"Sent Matrix Chunk {i+1} (Shape: {chunks[i].shape}) to {addr[0]}")
            except Exception as e:
                logger.error(f"{C_RED}Failed to send task: {e}{C_END}")

    async def user_input_loop(self):
        loop = asyncio.get_running_loop()
        while True:
            line = await loop.run_in_executor(None, input)
            if line.strip().lower() == 'start':
                await self.distribute_job()
            elif line.strip().lower() == 'quit':
                logger.info("Shutting down Master...")
                sys.exit(0)

    async def run(self):
        self.server = await asyncio.start_server(self.handle_worker, '0.0.0.0', TCP_PORT, limit=BUFFER_LIMIT)
        logger.info(f"{C_GREEN}Master Server Active on 0.0.0.0:{TCP_PORT}{C_END}")
        logger.info(f"{C_YELLOW}>>> TYPE 'start' AND PRESS ENTER TO RUN DISTRIBUTED ML INFERENCE <<<{C_END}\n")
        await asyncio.gather(self.server.serve_forever(), self.broadcast_presence(), self.user_input_loop())

# =====================================================================
# WORKER NODE
# =====================================================================
class DiscoveryProtocol(asyncio.DatagramProtocol):
    def __init__(self, worker): self.worker = worker
    def datagram_received(self, data, addr):
        message = data.decode()
        if message.startswith("SWARM_MASTER:"):
            self.worker.master_ip = addr[0]
            self.worker.master_port = int(message.split(":")[1])

class WorkerNode:
    def __init__(self):
        self.master_ip = None
        self.master_port = None

    async def discover_master(self):
        logger.info(f"{C_BLUE}Worker Listening for UDP Broadcasts on Port {BROADCAST_PORT}...{C_END}")
        loop = asyncio.get_running_loop()
        transport, _ = await loop.create_datagram_endpoint(
            lambda: DiscoveryProtocol(self), local_addr=('0.0.0.0', BROADCAST_PORT), allow_broadcast=True)
        while self.master_ip is None: await asyncio.sleep(0.5)
        transport.close()
        logger.info(f"{C_GREEN}Discovered Master at {self.master_ip}:{self.master_port}{C_END}")

    async def connect_to_master(self):
        try:
            reader, writer = await asyncio.open_connection(self.master_ip, self.master_port, limit=BUFFER_LIMIT)
            logger.info(f"{C_GREEN}Connected successfully. Ready for ML computations.{C_END}")
            while True:
                data = await reader.readline()
                if not data: break
                message = json.loads(data.decode().strip())
                msg_type = message.get("type")
                
                if msg_type == "ping":
                    writer.write((json.dumps({"type": "pong"}) + "\n").encode())
                    await writer.drain()
                elif msg_type == "task" and message.get("task_type") == "ML_INFERENCE":
                    logger.info(f"{C_PURPLE}Received ML_INFERENCE Task Payload!{C_END}")
                    start_time = time.time()
                    
                    # Execute Heavy Computation: Matrix Dot Product
                    matrix = np.array(message.get("matrix_chunk"))
                    weights = np.array(message.get("weights"))
                    logger.info(f"Computing Matrix {matrix.shape} dotted with Vector {weights.shape}...")
                    
                    result_tensor = np.dot(matrix, weights)
                    
                    elapsed = time.time() - start_time
                    logger.info(f"{C_GREEN}Computed Tensor in {elapsed:.4f} seconds.{C_END}")
                    
                    writer.write((json.dumps({"type": "task_result", "result": result_tensor.tolist()}) + "\n").encode())
                    await writer.drain()
        except ConnectionRefusedError: logger.error(f"{C_RED}Master is offline.{C_END}")
        except ConnectionResetError: logger.error(f"{C_RED}Connection lost.{C_END}")
        finally: logger.info(f"{C_RED}Disconnected.{C_END}")

    async def run(self):
        await self.discover_master()
        await self.connect_to_master()

# =====================================================================
# CLI ENTRY POINT
# =====================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Swarm-AI Distributed Engine")
    parser.add_argument("--mode", choices=["master", "worker"], required=True, help="Run as 'master' or 'worker'")
    args = parser.parse_args()

    print(f"{C_CYAN}")
    print(r"""
     _____                      _____ _____ 
    /  ___|                    /  _  \_   _|
    \ `--.  __ _  ____ _ _ __  | | | | | |  
     `--. \/ _` |/ __/ _` | '_\| | | | | |  
    /\__/ | (_| | (_| (_| | |  \ \_/ /_| |_ 
    \____/ \__,_|\___\__,_|_|   \___/ \___/ """)
    print(f"{C_END}")

    try:
        if args.mode == "master":
            asyncio.run(MasterNode().run())
        elif args.mode == "worker":
            asyncio.run(WorkerNode().run())
    except KeyboardInterrupt:
        print(f"\n{C_RED}[!] Swarm Terminated Safely.{C_END}")
        sys.exit(0)
