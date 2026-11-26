from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram


class Metrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.requests = Counter(
            "quantserve_generate_requests_total",
            "Generation requests by method, route and status",
            ["method", "route", "status"],
            registry=self.registry,
        )
        for status in ("200", "422", "500", "502", "504"):
            self.requests.labels(method="POST", route="/v1/generate", status=status)
        self.duration = Histogram(
            "quantserve_generate_duration_seconds",
            "End-to-end generation request duration",
            buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60, 120),
            registry=self.registry,
        )

        self.in_flight = Gauge(
            "quantserve_generate_in_flight",
            "Generation requests currently in progress",
            registry=self.registry,
        )
        self.backend_failures = Counter(
            "quantserve_backend_failures_total",
            "Generation requests that failed at the backend",
            registry=self.registry,
        )
        self.backend_timeouts = Counter(
            "quantserve_backend_timeouts_total",
            "Generation requests that timed out at the backend",
            registry=self.registry,
        )
        self.backend_ready = Gauge(
            "quantserve_backend_ready",
            "Whether the configured backend model is ready (1 ready, 0 unavailable)",
            registry=self.registry,
        )
