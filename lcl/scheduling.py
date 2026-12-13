"""Scheduling for independent updates over a frozen training trace."""

from concurrent.futures import wait


def run_updates(executor, jobs):
    """Run jobs concurrently and collect results in submission order."""
    futures = [executor.submit(update, *arguments) for update, arguments in jobs]
    # Finish every update before the caller publishes state or handles an error.
    wait(futures)
    return [future.result() for future in futures]
