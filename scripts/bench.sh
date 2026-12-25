#!/bin/sh
# Builds the images, runs the tests on a real Redis, then the load test with two API
# servers. Needs Docker only. Everything it starts is removed again at the end.
set -eu
cd "$(dirname "$0")/.."
compose() { docker compose -p ragapi-bench -f docker-compose.yml -f docker-compose.bench.yml "$@"; }
trap 'code=$?; [ $code -eq 0 ] || compose logs --tail 60; compose --profile bench down -v --remove-orphans >/dev/null 2>&1' EXIT
compose --profile bench build
compose run --rm tests
compose up -d --wait api api2
mkdir -p results
compose run --rm -T load > results/load.json.tmp || { cat results/load.json.tmp; rm results/load.json.tmp; exit 1; }
mv results/load.json.tmp results/load.json
cat results/load.json
