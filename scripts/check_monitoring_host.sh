#!/usr/bin/env bash
# Read-only capacity check on the Linux VM that actually serves the API.
set -euo pipefail
if [[ "$(uname -s)" != Linux ]]; then
  echo "Executar na VM Linux da API, nao no Mac." >&2
  exit 1
fi
docker info >/dev/null
storage_path=$(docker info --format '{{.DockerRootDir}}')
available_kib=$(df -Pk "$storage_path" | awk 'NR==2 {print $4}')
memory_kib=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
echo "Host: $(hostname); CPUs: $(nproc)"
echo "Disco Docker livre: ${available_kib} KiB; memoria disponivel: ${memory_kib} KiB"
docker ps --format '{{.Names}} {{.Ports}}'
if (( available_kib < 5 * 1024 * 1024 || memory_kib < 1536 * 1024 )); then
  echo "Sem margem inicial: reservar pelo menos 5 GiB de disco e 1.5 GiB de RAM antes da monitorizacao." >&2
  exit 1
fi
echo "Margem inicial confirmada; medir novamente durante batches reais."
