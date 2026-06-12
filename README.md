# Perp Strategy Lab

Rule-based perpetual futures strategy exploration — no fixed strategies, pure rules only.

- Define strategies in YAML (RSI, volume, volume profile, EMA, MACD)
- Sweep parameters and search pattern families
- Walk-forward validation with venue friction (Hyperliquid, Drift, Jupiter)
- Paper trading before live capital

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run.py list
python run.py fetch --asset BTC --days 60
python run.py explore --config configs/experiments/_template.yaml
python run.py search --assets BTC,ETH --days 90 --min-trades 5
```

## Install via LLM Tools Hub

```bash
cd ~/llm-tools-hub
python -m llm_tools_hub install plugin-trading-lab
```

Or: `bash scripts/setup-trading-lab.sh`