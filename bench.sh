#!/bin/bash
# Speed tests on the fox prompt, seed 42. Waits for an empty queue before each run so phone clips go first.
cd "$(dirname "$0")"
idle() { while [ "$(curl -s -m 5 localhost:8188/api/queue | jq '(.queue_running+.queue_pending)|length')" != 0 ]; do sleep 3; done; }
for o in "$@"; do idle; echo "== $o"; python3 render.py prompts/fox.txt --size 1344x768 $o | cut -c1-500; done
