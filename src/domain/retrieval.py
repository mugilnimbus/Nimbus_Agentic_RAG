from dataclasses import dataclass


@dataclass(slots=True)
class RetrievedUnit:
    unit_id: str
    asset_id: str
    asset_name: str
    chunking_strategy: str
    unit_type: str
    title: str
    text: str
    score: float = 0.0
