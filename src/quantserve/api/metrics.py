from prometheus_client import CollectorRegistry, Counter, Histogram


class Metrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.requests = Counter(
            "quantserve_generate_requests_total",
            "Generation requests by HTTP status",
            ["status"],
            registry=self.registry,
        )
        self.duration = Histogram(
            "quantserve_generate_duration_seconds",
            "End-to-end generation request duration",
            buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60, 120),
            registry=self.registry,
        )
