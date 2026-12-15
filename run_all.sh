#!/bin/sh
set -e
cd "$(dirname "$0")"
sh scripts/get_data.sh
python3 -m mpc.fleet
python3 -m mpc.simulate > /dev/null
python3 scripts/make_example.py > /dev/null
python3 -m pytest -q
python3 check_readme_numbers.py
