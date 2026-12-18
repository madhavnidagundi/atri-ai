import io
import os
import sys
import json
import time
import shutil
import socket
import threading
import subprocess
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import psutil
from PIL import Image

PORT = 8000
URL = "http://127.0.0.1:8000"
LIMIT_MB = 512

memory_log = []
phase = "idle"
stop_sampling = False
oom_kills = 0
use_docker = False
if shutil.which("docker") is not None:
    check = subprocess.run(["docker", "info"], capture_output=True, text=True)
    if check.returncode == 0:
        use_docker = True


def run_cmd(cmd):
    result = subprocess.run(cmd, capture_output=True, text=True)
    return result.stdout.strip()


def to_mb(text):
    used = text.split("/")[0].strip()
    if used.endswith("GiB"):
        return float(used[:-3]) * 1024
    if used.endswith("MiB"):
        return float(used[:-3])
    if used.endswith("KiB"):
        return float(used[:-3]) / 1024
    if used.endswith("B"):
        return float(used[:-1]) / (1024 * 1024)
    return 0


def get_memory(target):
    if use_docker:
        out = run_cmd(["docker", "stats", "--no-stream", "--format", "{{.MemUsage}}", target])
        if out == "":
            return None
        return to_mb(out)
    try:
        total = target.memory_info().rss
        for child in target.children(recursive=True):
            total += child.memory_info().rss
        return total / (1024 * 1024)
    except psutil.NoSuchProcess:
        return None


def sample_memory(target):
    global oom_kills
    start = time.time()
    while not stop_sampling:
        mem = get_memory(target)
        if mem is not None:
            memory_log.append([round(time.time() - start, 1), mem, phase])
            if not use_docker and mem > LIMIT_MB:
                print("memory went over", LIMIT_MB, "MB, killing server (counted as OOM kill)")
                stop_server(target)
                oom_kills += 1
        time.sleep(1)


def send_image(png):
    req = urllib.request.Request(URL + "/predict", data=png, headers={"Content-Type": "image/png"})
    start = time.perf_counter()
    with urllib.request.urlopen(req, timeout=60) as r:
        r.read()
    return (time.perf_counter() - start) * 1000


def run_test(pngs, workers):
    start = time.perf_counter()
    if workers == 1:
        latencies = []
        for png in pngs:
            latencies.append(send_image(png))
    else:
        with ThreadPoolExecutor(workers) as pool:
            latencies = list(pool.map(send_image, pngs))
    total_time = time.perf_counter() - start
    rps = len(pngs) / total_time
    p95 = float(np.percentile(latencies, 95))
    return rps, p95


def kill_old_servers():
    for p in psutil.process_iter(["pid", "cmdline"]):
        try:
            cmd = " ".join(p.info["cmdline"] or [])
            if "serve:app" in cmd and p.pid != os.getpid():
                print("killing old server process", p.pid)
                p.kill()
        except Exception:
            pass
    time.sleep(1)


def get_free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def start_server(variant):
    global PORT, URL
    models = os.path.abspath("models")
    if use_docker:
        container = "atri-serve-" + variant
        run_cmd(["docker", "rm", "-f", container])
        run_cmd(["docker", "run", "-d", "--name", container, "--memory=512m", "--memory-swap=512m", "--cpus=1",
                 "-p", "8000:8000", "-e", "VARIANT=" + variant, "-v", models + ":/models", "atri-edge:latest",
                 "uvicorn", "serve:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"])
        return container

    kill_old_servers()
    PORT = get_free_port()
    URL = "http://127.0.0.1:" + str(PORT)
    env = os.environ.copy()
    env["VARIANT"] = variant
    env["MODEL_DIR"] = models
    server = subprocess.Popen([sys.executable, "-m", "uvicorn", "serve:app", "--host", "127.0.0.1",
                               "--port", str(PORT), "--workers", "1", "--log-level", "warning"], env=env)
    proc = psutil.Process(server.pid)
    time.sleep(2)
    for p in [proc] + proc.children(recursive=True):
        try:
            p.cpu_affinity([0])
        except Exception:
            pass
    return proc


def get_peak(target):
    global oom_kills
    if use_docker:
        peak = run_cmd(["docker", "exec", target, "cat", "/sys/fs/cgroup/memory.peak"])
        events = run_cmd(["docker", "exec", target, "cat", "/sys/fs/cgroup/memory.events"])
        for line in events.split("\n"):
            if line.startswith("oom_kill "):
                oom_kills = int(line.split()[1])
        if run_cmd(["docker", "inspect", "-f", "{{.State.OOMKilled}}", target]) == "true":
            oom_kills = max(oom_kills, 1)
        if peak.isdigit():
            return int(peak) / (1024 * 1024)
        return max([m[1] for m in memory_log])

    peak = max([m[1] for m in memory_log])
    try:
        total = 0
        for p in [target] + target.children(recursive=True):
            info = p.memory_info()
            if hasattr(info, "peak_wset"):
                total += info.peak_wset
        peak = max(peak, total / (1024 * 1024))
    except psutil.NoSuchProcess:
        pass
    return peak


def stop_server(target):
    if use_docker:
        run_cmd(["docker", "rm", "-f", target])
    else:
        try:
            for child in target.children(recursive=True):
                child.kill()
            target.kill()
        except psutil.NoSuchProcess:
            pass


def main():
    global phase, stop_sampling

    if len(sys.argv) < 3 or sys.argv[1] != "--variant":
        print("usage: python stress.py --variant V5")
        return
    variant = sys.argv[2]
    print("using docker:", use_docker)

    target = start_server(variant)

    ready = False
    for i in range(60):
        try:
            urllib.request.urlopen(URL + "/health", timeout=1)
            ready = True
            break
        except Exception:
            time.sleep(1)
    if not ready:
        print("server did not start")
        stop_server(target)
        return

    test_x = np.load("models/data/test_x.npy")
    pngs = []
    for img in test_x:
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, format="PNG")
        pngs.append(buf.getvalue())

    sampler = threading.Thread(target=sample_memory, args=(target,))
    sampler.start()
    time.sleep(2)

    phase = "sequential"
    seq_rps, seq_p95 = run_test(pngs, 1)
    print(variant, "sequential:", round(seq_rps, 1), "req/s, p95", round(seq_p95, 1), "ms")

    phase = "concurrent4"
    conc_rps, conc_p95 = run_test(pngs, 4)
    print(variant, "4 clients:", round(conc_rps, 1), "req/s, p95", round(conc_p95, 1), "ms")

    time.sleep(2)
    stop_sampling = True
    sampler.join()

    peak_mb = get_peak(target)
    stop_server(target)

    print(variant, "peak memory:", round(peak_mb, 1), "MB, oom kills:", oom_kills)
    result = {
        "seq_rps": seq_rps,
        "conc4_rps": conc_rps,
        "seq_p95_ms": seq_p95,
        "p95_ms": conc_p95,
        "peak_mem_mb": peak_mb,
        "oom_kills": oom_kills,
        "used_docker": use_docker,
        "mem_samples": memory_log,
    }
    os.makedirs("results", exist_ok=True)
    with open("results/stress_" + variant + ".json", "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
