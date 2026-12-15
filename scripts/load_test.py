import argparse
import statistics
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests

from anomaly.registry import PROBE


def measure(url, concurrency, n):
    body = PROBE.model_dump(mode="json")

    def request(_):
        start = time.perf_counter()
        requests.post(url + "/score", json=body, timeout=15).raise_for_status()
        return (time.perf_counter() - start) * 1000

    request(0)
    with ThreadPoolExecutor(concurrency) as pool:
        start = time.perf_counter()
        timings = list(pool.map(request, range(n)))
        elapsed = time.perf_counter() - start
    return n / elapsed, *np.percentile(timings, [50, 95])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--requests", type=int, default=100)
    args = parser.parse_args()
    print("clients,run,rps,p50_ms,p95_ms")
    for c in (1, 2, 3):
        results = []
        for i in range(3):
            values = measure(args.url, c, args.requests)
            results.append(values)
            print(c, i + 1, *np.round(values, 2), sep=",")
        for fn in (statistics.mean, statistics.median):
            print(c, fn.__name__, *(round(fn(col), 2) for col in zip(*results)), sep=",")
