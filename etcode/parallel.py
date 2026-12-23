"""Run a few blocking jobs at the same time."""
from __future__ import annotations

import queue
import threading


def run_all(jobs, on_done=None) -> list:
    """Run each job(cancel) in its own thread. Returns results in job order; a job that failed
    gives its exception instead. on_done(index, result) is called here, in the calling thread, as
    each one finishes. Ctrl+C sets the cancel event and returns at once: the threads are daemons,
    because a request that is already waiting for a provider cannot be stopped."""
    cancel = threading.Event()
    finished: queue.Queue = queue.Queue()

    def work(index, job):
        try:
            result = job(cancel)
        except BaseException as error:
            result = error
        finished.put((index, result))

    for index, job in enumerate(jobs):
        threading.Thread(target=work, args=(index, job), daemon=True).start()

    results: list = [None] * len(jobs)
    remaining = len(jobs)
    try:
        while remaining:
            try:
                index, result = finished.get(timeout=0.2)   # short waits keep Ctrl+C working on Windows
            except queue.Empty:
                continue
            remaining -= 1
            results[index] = result
            if on_done:
                on_done(index, result)
    except BaseException:
        cancel.set()
        raise
    return results
