import pynvml
import time
import csv
import argparse
import socket
from datetime import datetime

def monitor(interval, output_file, device_index=0):
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
    hostname = socket.gethostname()
    
    print(f"Starting monitoring on {hostname} GPU {device_index}...")
    
    with open(output_file, 'w', newline='') as csvfile:
        fieldnames = ['timestamp', 'hostname', 'gpu_id', 'power_watts', 'sm_clock_mhz', 'mem_clock_mhz', 'utilization_gpu']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        
        try:
            while True:
                now = time.time()
                power = pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0
                # sm_clock = pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_SM)
                sm_clock = pynvml.nvmlDeviceGetApplicationsClock(handle, pynvml.NVML_CLOCK_SM)
                mem_clock = pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_MEM)
                util = pynvml.nvmlDeviceGetUtilizationRates(handle).gpu
                
                writer.writerow({
                    'timestamp': now,
                    'hostname': hostname,
                    'gpu_id': device_index,
                    'power_watts': power,
                    'sm_clock_mhz': sm_clock,
                    'mem_clock_mhz': mem_clock,
                    'utilization_gpu': util
                })
                time.sleep(interval)
        except KeyboardInterrupt:
            print("Monitoring stopped.")
        finally:
            pynvml.nvmlShutdown()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--interval", type=float, default=0.01, help="Sampling interval in seconds")
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--device-index", type=int, default=0)
    args = parser.parse_args()
    
    monitor(args.interval, args.output, args.device_index)