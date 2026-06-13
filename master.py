import asyncio
import json
import socket
import logging
import time
from collections import Counter

# Configure logging to show basic terminal output
logging.basicConfig(level=logging.INFO, format='[+] %(message)s')

BROADCAST_PORT = 50000
TCP_PORT = 50001
HEARTBEAT_INTERVAL = 5

class MasterNode:
    def __init__(self):
        self.workers = {}  # writer -> last_heartbeat timestamp
        self.server = None
        
        # Dataset for Phase 3: Large text block
        base_text = """
        Artificial intelligence is intelligence demonstrated by machines, as opposed to the natural intelligence 
        displayed by animals including humans. AI research has been defined as the field of study of intelligent agents, 
        which refers to any system that perceives its environment and takes actions that maximize its chance of achieving its goals.
        Distributed computing is a field of computer science that studies distributed systems. A distributed system is a system 
        whose components are located on different networked computers, which communicate and coordinate their actions by passing messages 
        to one another. The components interact with one another in order to achieve a common goal.
        Machine learning is a subfield of artificial intelligence that involves the development of algorithms and statistical models 
        that computer systems use to perform a specific task without using explicit instructions, relying on patterns and inference instead.
        """
        
        # Multiply to simulate a large document (1000 repetitions)
        self.dataset = (base_text + " ") * 1000 
        
        # Job State
        self.job_in_progress = False
        self.expected_results = 0
        self.received_results = 0
        self.global_word_counts = Counter()
        self.start_time = 0

    async def broadcast_presence(self):
        """Broadcast UDP packets to announce presence to workers on the local network."""
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        
        message = f"SWARM_MASTER:{TCP_PORT}".encode()
        logging.info(f"Master started broadcasting presence on UDP port {BROADCAST_PORT}")
        
        while True:
            try:
                sock.sendto(message, ('<broadcast>', BROADCAST_PORT))
            except Exception:
                pass
            await asyncio.sleep(2)

    async def handle_worker(self, reader, writer):
        """Handle incoming TCP connection from a worker node."""
        addr = writer.get_extra_info('peername')
        logging.info(f"Worker Node connected from IP {addr[0]}:{addr[1]}")
        
        self.workers[writer] = time.time()
        asyncio.create_task(self.monitor_worker(writer))

        try:
            while True:
                data = await reader.readline()
                if not data:
                    break
                
                message = json.loads(data.decode().strip())
                msg_type = message.get("type")
                
                if msg_type == "pong":
                    self.workers[writer] = time.time()
                    
                elif msg_type == "task_result":
                    # Expecting a dictionary of word counts: {"word": count}
                    result_dict = message.get('result', {})
                    self.received_results += 1
                    
                    # Merge dictionaries using Counter
                    self.global_word_counts.update(result_dict)
                    logging.info(f"Received word frequencies from {addr[0]}. Found {len(result_dict)} unique words in chunk.")
                    
                    # If all workers have responded, finish the job
                    if self.job_in_progress and self.received_results == self.expected_results:
                        elapsed = time.time() - self.start_time
                        logging.info("="*50)
                        logging.info(f"ALL WORKERS FINISHED!")
                        logging.info(f"Top 10 Most Frequent Words:")
                        
                        # Print Top 10 words
                        for word, count in self.global_word_counts.most_common(10):
                            logging.info(f"   '{word}': {count} times")
                            
                        logging.info(f"Total Unique Words: {len(self.global_word_counts)}")
                        logging.info(f"Time Taken: {elapsed:.3f} seconds")
                        logging.info("="*50)
                        self.job_in_progress = False
                        
        except ConnectionResetError:
            pass
        except Exception as e:
            logging.error(f"Error with worker {addr[0]}: {e}")
        finally:
            logging.info(f"Worker Node disconnected: {addr[0]}:{addr[1]}")
            if writer in self.workers:
                del self.workers[writer]
            writer.close()

    async def monitor_worker(self, writer):
        """Send heartbeats (ping) and check timeouts."""
        addr = writer.get_extra_info('peername')
        while writer in self.workers:
            if time.time() - self.workers[writer] > HEARTBEAT_INTERVAL * 2 + 1:
                logging.info(f"Worker {addr[0]} timed out. Dropping connection.")
                writer.close()
                if writer in self.workers:
                    del self.workers[writer]
                break
                
            try:
                ping_msg = json.dumps({"type": "ping"}) + "\n"
                writer.write(ping_msg.encode())
                await writer.drain()
            except Exception:
                break
            await asyncio.sleep(HEARTBEAT_INTERVAL)

    def chunk_string(self, text, n):
        """Split a large string into n approximately equal chunks."""
        if n == 0: return []
        chunk_size = len(text) // n
        chunks = []
        for i in range(n):
            start = i * chunk_size
            # The last chunk takes the rest of the string
            end = len(text) if i == n - 1 else (i + 1) * chunk_size
            chunks.append(text[start:end])
        return chunks

    async def distribute_job(self):
        """Chunk the dataset and distribute tasks to all active workers."""
        if not self.workers:
            logging.info("No workers connected! Cannot start job.")
            return
        
        if self.job_in_progress:
            logging.info("A job is already in progress.")
            return

        worker_list = list(self.workers.keys())
        num_workers = len(worker_list)
        logging.info(f"Starting job: Splitting massive text document ({len(self.dataset)} chars) into {num_workers} chunks.")
        
        # Reset State
        self.job_in_progress = True
        self.expected_results = num_workers
        self.received_results = 0
        self.global_word_counts = Counter()
        self.start_time = time.time()
        
        # Split Data
        chunks = self.chunk_string(self.dataset, num_workers)
        
        # Dispatch
        for i, writer in enumerate(worker_list):
            chunk = chunks[i]
            addr = writer.get_extra_info('peername')
            task_msg = json.dumps({
                "type": "task",
                "task_type": "TEXT_TASK",
                "task_data": chunk
            }) + "\n"
            
            try:
                writer.write(task_msg.encode())
                await writer.drain()
                logging.info(f"Sent chunk {i+1}/{num_workers} (size: {len(chunk)} chars) to {addr[0]}")
            except Exception as e:
                logging.error(f"Failed to send task to {addr[0]}: {e}")

    async def user_input_loop(self):
        """Listen for CLI commands to start jobs."""
        loop = asyncio.get_running_loop()
        while True:
            line = await loop.run_in_executor(None, input)
            line = line.strip().lower()
            if line == 'start':
                await self.distribute_job()
            elif line == 'quit':
                logging.info("Shutting down...")
                break

    async def run(self):
        """Main loop to start all Master services."""
        self.server = await asyncio.start_server(self.handle_worker, '0.0.0.0', TCP_PORT, limit=1024 * 1024 * 10)
        
        logging.info(f"Master TCP server listening on 0.0.0.0:{TCP_PORT}")
        logging.info(">>> TYPE 'start' AND PRESS ENTER TO BEGIN DISTRIBUTED TEXT ANALYSIS <<<")

        await asyncio.gather(
            self.server.serve_forever(),
            self.broadcast_presence(),
            self.user_input_loop()
        )

if __name__ == "__main__":
    master = MasterNode()
    try:
        asyncio.run(master.run())
    except KeyboardInterrupt:
        logging.info("Master shutting down.")
