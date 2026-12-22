"""Shared CSI pools and optional experiment reports."""
import json

POOLS = ("csi300", "csi500")


def read_json(path):
    """Read a JSON report, treating a missing optional report as empty."""
    try:
        return json.loads(path.read_bytes())
    except FileNotFoundError:
        return {}
