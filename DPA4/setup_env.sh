#!/bin/bash
# Compatibility entry point. The canonical DPA4 specification and build logic
# live in benchmark_envs/dpa4.yml and benchmarks/setup_envs.sh.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$SCRIPT_DIR/../benchmarks/setup_envs.sh" DPA4
