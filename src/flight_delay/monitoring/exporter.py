"""Render operational HTTP metrics in Prometheus text format."""

import json
from flight_delay.monitoring import quality, store


def exposition(path, *, api_up=False, api_monitoring_ok=False, collected_at=0):
    rows = store.snapshot(path)
    lines = [
        "# TYPE flight_api_up gauge",
        f"flight_api_up {int(api_up)}",
        "# TYPE flight_api_monitoring_write_ok gauge",
        f"flight_api_monitoring_write_ok {int(api_monitoring_ok)}",
        "# TYPE flight_monitor_collection_timestamp_seconds gauge",
        f"flight_monitor_collection_timestamp_seconds {collected_at}",
        "# TYPE flight_http_requests_total counter",
        "# TYPE flight_http_request_duration_seconds histogram",
    ]
    for row in rows:
        labels = f'route={json.dumps(row["route"])},status="{row["status"]}"'
        lines.append(f"flight_http_requests_total{{{labels}}} {row['requests']}")
        name = "flight_http_request_duration_seconds"
        for bound, count in zip(store.BUCKETS, row["buckets"]):
            lines.append(f'{name}_bucket{{{labels},le="{bound}"}} {count}')
        lines.extend(
            [
                f'{name}_bucket{{{labels},le="+Inf"}} {row["requests"]}',
                f"{name}_count{{{labels}}} {row['requests']}",
                f"{name}_sum{{{labels}}} {row['seconds']}",
            ]
        )
    lines.extend(quality.exposition_lines(
        path,
        quality.load_reference(),
    ))
    return "\n".join(lines) + "\n"
