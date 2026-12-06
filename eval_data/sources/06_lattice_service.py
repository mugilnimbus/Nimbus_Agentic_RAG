"""Lattice request normalizer and circuit-breaker component."""

from dataclasses import dataclass


MARKER = "LATTICE-CB-275"


def normalize_ticket(ticket_id: str) -> str:
    """Remove surrounding whitespace and normalize the identifier to uppercase."""
    return ticket_id.strip().upper()


@dataclass
class CircuitBreaker:
    """Application-layer breaker used before calls reach the transport adapter."""

    timeout_seconds: float = 2.75
    failure_limit: int = 4

    def should_open(self, consecutive_failures: int) -> bool:
        return consecutive_failures >= self.failure_limit


class LatticeService:
    """Service layer that coordinates normalization and transport."""

    def __init__(self, transport, breaker: CircuitBreaker | None = None) -> None:
        self.transport = transport
        self.breaker = breaker or CircuitBreaker()

    def fetch(self, ticket_id: str) -> dict:
        clean = normalize_ticket(ticket_id)
        return self.transport.get(clean, timeout=self.breaker.timeout_seconds)
