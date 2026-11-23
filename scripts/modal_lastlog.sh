#!/usr/bin/env bash
# stdout of the most recent inkling-decider app (or the Nth most recent: $1)
N=${1:-0}
ID=$(uvx modal app list --json 2>/dev/null | python3 -c "import json,sys;a=[x for x in json.load(sys.stdin) if x['description']=='inkling-decider'];a.sort(key=lambda x:x['created_at'],reverse=True);print(a[$N]['app_id'])")
uvx modal app logs "$ID" -s stdout -n ${2:-3000}
