#!/bin/zsh
set -e
cd "$(dirname "$0")"
if [[ ! -x .venv/bin/python ]]; then
  print "Не найдено окружение .venv. Порядок установки описан в README.md."
  exit 1
fi
exec .venv/bin/python main.py "$@"
