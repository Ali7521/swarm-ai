import asyncio
import json
import logging
import time
import string
from collections import Counter

# Configure logging to show basic terminal output
logging.basicConfig(level=logging.INFO, format='[+] %(message)s')

BROADCAST_PORT = 50000

class DiscoveryProtocol(asyncio.DatagramProtocol):
    """Protocol to handle incoming UDP broadcast packets."""
    def __init__(self, worker):
        self.worker = worker

    def datagram_received(self, data, addr):
        message = data.decode()
        if message.startswith("SWARM_MASTER:"):
            # Master found! Extract the IP and TCP port
            self.worker.master_ip = addr[0]
            self.worker.master_port = int(message.split(":")[1])

class WorkerNode:
    def __init__(self):
        self.master_ip = None
        self.master_port = None

    async def discover_master(self):
        """Listen for UDP broadcasts from the master on the local network."""
        logging.info(f"Worker started. Listening for Master broadcasts on UDP port {BROADCAST_PORT}...")
        
        loop = asyncio.get_running_loop()
        transport, protocol = await loop.create_datagram_endpoint(
            lambda: DiscoveryProtocol(self),
            local_addr=('0.0.0.0', BROADCAST_PORT),
            allow_broadcast=True
        )
        
        # Wait until the master is discovered
        while self.master_ip is None:
            await asyncio.sleep(0.5)
            
        transport.close()
        logging.info(f"Discovered Master at {self.master_ip}:{self.master_port}")

    def clean_and_count_text(self, text):
        """Basic NLP: clean punctuation, lowercase, and count words."""
        # 1. Lowercase
        text = text.lower()
        # 2. Remove punctuation
        text = text.translate(str.maketrans('', '', string.punctuation))
        # 3. Tokenize by whitespace
        words = text.split()
        # 4. Count frequencies
        word_counts = dict(Counter(words))
        return word_counts

    async def connect_to_master(self):
        """Establish a TCP connection with the discovered master."""
        logging.info(f"Connecting to Master at {self.master_ip}:{self.master_port}...")
        try:
            reader, writer = await asyncio.open_connection(self.master_ip, self.master_port, limit=1024 * 1024 * 10)
            logging.info("Connected successfully. Ready for computing tasks.")
            
            while True:
                data = await reader.readline()
                if not data:
                    break
                
                message = json.loads(data.decode().strip())
                msg_type = message.get("type")
                
                # Handle Heartbeat ping
                if msg_type == "ping":
                    pong_msg = json.dumps({"type": "pong"}) + "\n"
                    writer.write(pong_msg.encode())
                    await writer.drain()
                    
                # Handle incoming distributed tasks
                elif msg_type == "task":
                    task_type = message.get("task_type")
                    task_data = message.get("task_data", "")
                    
                    if task_type == "TEXT_TASK":
                        logging.info(f"Received TEXT_TASK with a text chunk of {len(task_data)} characters.")
                        start_time = time.time()
                        
                        # Execute NLP computation: Map Word Frequencies
                        result_dict = self.clean_and_count_text(task_data)
                        
                        elapsed = time.time() - start_time
                        logging.info(f"Processed text chunk in {elapsed:.4f} seconds. Found {len(result_dict)} unique words.")
                        
                        # Send result dictionary back to Master
                        result_msg = json.dumps({
                            "type": "task_result",
                            "result": result_dict
                        }) + "\n"
                        writer.write(result_msg.encode())
                        await writer.drain()
                        
        except ConnectionRefusedError:
            logging.error("Connection refused. Master might be down.")
        except ConnectionResetError:
            logging.error("Connection lost.")
        except Exception as e:
            logging.error(f"Worker error: {e}")
        finally:
            logging.info("Disconnected from Master.")

    async def run(self):
        """Main loop for the Worker node."""
        await self.discover_master()
        await self.connect_to_master()

if __name__ == "__main__":
    worker = WorkerNode()
    try:
        asyncio.run(worker.run())
    except KeyboardInterrupt:
        logging.info("Worker shutting down.")
