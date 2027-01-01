"""Kaggle SDK serializes timedelta.seconds without complete days."""

from datetime import timezone


def available(client):
    stats = client.kernels.kernels_api_client.get_accelerator_quota_statistics()
    gpu = stats.gpu_quota
    allowed = gpu.total_time_allowed.total_seconds()
    used = gpu.time_used.total_seconds() if gpu.time_used else 0
    reserved = gpu.time_reserved.total_seconds() if gpu.time_reserved else 0
    refresh = stats.quota_refresh_time
    if refresh.tzinfo is None:
        refresh = refresh.replace(tzinfo=timezone.utc)
    return allowed - used - reserved, refresh.isoformat()
