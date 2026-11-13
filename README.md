# Delay-Aware Transit Planner

Predicts Metro Vancouver bus delays and plans routes using TransLink GTFS data and ECCC weather.

## Setup

Requires Python 3.11 or newer.

### Windows (PowerShell)

The venv does not need activating. Call its Python directly:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip install -e .
.venv\Scripts\python.exe -m pre_commit install
Copy-Item .env.example .env
```

### Mac/Linux

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install -e .
.venv/bin/python -m pre_commit install
cp .env.example .env
```

Then put your own API key in `.env`. Never commit or share it.

## Run the logger in dry-run mode

A dry run makes no network calls and saves fake feed files:

```powershell
.venv\Scripts\python.exe -m transit.logger.poll --dry-run --max-ticks 3 --interval 2
```

On Mac/Linux, use `.venv/bin/python` instead.

**Never run `--dry-run` on the logging machine.** It writes fake files to `data/raw/` and
increments the real request counter in `logs/request_count.json`.

## Running the logger

The real logger runs 24/7 on an Ubuntu cloud server as a systemd service, with a cron health
check that can alert a Discord channel. Follow [deploy/SETUP.md](deploy/SETUP.md) step by step.

Only one logger may use a given API key at a time; two would exceed the 1,000 requests/day cap.

## Checks

```powershell
.venv\Scripts\python.exe -m ruff check .
.venv\Scripts\python.exe -m black --check .
.venv\Scripts\python.exe -m pytest -q
```

## Attribution

Some of the data used in this product or service is provided by permission of TransLink. TransLink assumes no responsibility for the accuracy or currency of the Data used in this product or service.
