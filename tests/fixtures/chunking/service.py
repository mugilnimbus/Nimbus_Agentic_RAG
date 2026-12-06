"""Small code fixture with structural boundaries."""

class QuotaService:
    def remaining(self, limit: int, used: int) -> int:
        return max(0, limit - used)


def format_quota(value: int) -> str:
    return f"{value} requests remaining"
