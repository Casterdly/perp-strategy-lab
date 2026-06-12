#!/usr/bin/env python3
"""Unified income hub — serves visual dashboard + JSON API for perp + liquidation data."""
from __future__ import annotations

import json
import mimetypes
import re
import urllib.request
from collections import defaultdict
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DASHBOARD_DIR = Path(__file__).resolve().parent


def load_paths() -> dict[str, Path]:
    cfg = ROOT / "hub_paths.yaml"
    paths: dict[str, Path] = {
        "perp_results": ROOT / "results",
        "perp_experiments": ROOT / "experiments",
        "liquidation_watch_logs": ROOT.parent / "liquidation-watch" / "logs",
        "morpho_bot_logs": ROOT.parent / "morpho-blue-liquidation-bot" / "logs",
        "morpho_env": ROOT.parent / "morpho-blue-liquidation-bot" / ".env",
        "burner_wallet": ROOT.parent / "morpho-blue-liquidation-bot" / ".burner-wallet.json",
    }
    if cfg.exists():
        for line in cfg.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or ":" not in line:
                continue
            key, val = line.split(":", 1)
            key, val = key.strip(), val.strip()
            p = Path(val)
            if not p.is_absolute():
                p = (ROOT / p).resolve()
            paths[key] = p
    return paths


PATHS = load_paths()


def read_jsonl(path: Path, limit: int = 500) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    lines = path.read_text().splitlines()
    out: list[dict[str, Any]] = []
    for line in lines[-limit:]:
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def parse_env_file(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    env: dict[str, str] = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        env[k.strip()] = v.strip()
    return env


def eth_balance(address: str, rpc: str) -> float | None:
    payload = json.dumps({
        "jsonrpc": "2.0",
        "method": "eth_getBalance",
        "params": [address, "latest"],
        "id": 1,
    }).encode()
    try:
        req = urllib.request.Request(
            rpc,
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read())
        wei = int(data.get("result", "0x0"), 16)
        return wei / 1e18
    except Exception:
        return None


def perp_results() -> list[dict[str, Any]]:
    results_dir = PATHS["perp_results"]
    if not results_dir.exists():
        return []
    runs: list[dict[str, Any]] = []
    for meta_path in sorted(results_dir.glob("*/meta.json"), reverse=True):
        try:
            meta = json.loads(meta_path.read_text())
            meta["path"] = str(meta_path.parent.name)
            runs.append(meta)
        except (json.JSONDecodeError, OSError):
            continue
    return runs[:50]


def perp_equity(run_id: str) -> list[dict[str, Any]]:
    eq_path = PATHS["perp_results"] / run_id / "equity.csv"
    if not eq_path.exists():
        return []
    rows: list[dict[str, Any]] = []
    lines = eq_path.read_text().splitlines()
    if len(lines) < 2:
        return []
    for line in lines[1:]:
        parts = line.split(",", 1)
        if len(parts) < 2:
            continue
        ts, equity = parts[0].strip(), parts[1].strip()
        rows.append({"timestamp": ts, "equity": equity})
    step = max(1, len(rows) // 400)
    return rows[::step]


def liquidation_events() -> dict[str, Any]:
    morpho_mac = read_jsonl(PATHS["morpho_bot_logs"] / "phase1-monitor.jsonl", 2000)
    morpho_hub = read_jsonl(PATHS["liquidation_watch_logs"] / "morpho.jsonl", 2000)
    euler = read_jsonl(PATHS["liquidation_watch_logs"] / "euler.jsonl", 500)
    radar = read_jsonl(PATHS["liquidation_watch_logs"] / "radar.jsonl", 200)

    scans: dict[str, dict] = {}
    opportunities: list[dict] = []
    watches: list[dict] = []

    for src, events in (("mac", morpho_mac), ("janet", morpho_hub)):
        for e in events:
            if e.get("level") == "scan":
                key = f"{e.get('chainId')}-{src}"
                scans[key] = {**e, "source": src}
            elif e.get("level") == "opportunity":
                opportunities.append({**e, "source": src})
            elif e.get("level") == "watch":
                watches.append({**e, "source": src})

    opportunities.sort(key=lambda x: x.get("ts", ""), reverse=True)
    watches.sort(key=lambda x: x.get("healthFactor", 99))
    euler_scans = [e for e in euler if e.get("level") == "scan"][-8:]
    radar_signals = [e for e in radar if e.get("level") in ("signal", "opportunity")][-15:]

    return {
        "scans": list(scans.values()),
        "opportunities": opportunities[:30],
        "watches": watches[:40],
        "euler": euler_scans,
        "radar": radar_signals,
    }


def wallet_status() -> dict[str, Any]:
    env = parse_env_file(PATHS["morpho_env"])
    burner_path = PATHS["burner_wallet"]
    address = None
    if burner_path.exists():
        try:
            address = json.loads(burner_path.read_text()).get("address")
        except (json.JSONDecodeError, OSError):
            pass

    rpc = env.get("RPC_URL_8453", "https://mainnet.base.org")
    executor = env.get("EXECUTOR_ADDRESS_8453", "").strip()
    has_key = bool(env.get("LIQUIDATION_PRIVATE_KEY_8453", "").strip())

    balance = eth_balance(address, rpc) if address else None

    return {
        "address": address,
        "balanceEth": balance,
        "executorDeployed": bool(executor and executor != "0x" and len(executor) > 10),
        "executorAddress": executor or None,
        "privateKeyConfigured": has_key,
        "phase": "observe" if not executor else "ready",
        "funded": (balance or 0) > 0,
        "rpc": rpc.split("/")[2] if rpc else None,
    }


def rewards_events() -> dict[str, Any]:
    events = read_jsonl(PATHS["liquidation_watch_logs"] / "rewards.jsonl", 500)
    scans = [e for e in events if e.get("level") == "scan"][-3:]
    opportunities = [e for e in events if e.get("level") == "opportunity"][-20:]
    opportunities.sort(key=lambda x: x.get("totalApr", 0), reverse=True)
    return {"scans": scans, "opportunities": opportunities}


def funding_events() -> dict[str, Any]:
    events = read_jsonl(PATHS["liquidation_watch_logs"] / "funding.jsonl", 300)
    scans = [e for e in events if e.get("level") == "scan"][-3:]
    signals = [e for e in events if e.get("level") in ("signal", "watch")][-20:]
    signals.sort(key=lambda x: abs(x.get("fundingAprPct", 0)), reverse=True)
    return {"scans": scans, "signals": signals}


def oos_gates() -> dict[str, Any]:
    path = PATHS["perp_experiments"] / "oos_gates.json"
    if not path.exists():
        return {"gates": [], "passed_count": 0, "total": 0, "hyperliquid_live_allowed": False}
    try:
        return json.loads(path.read_text())
    except (json.JSONDecodeError, OSError):
        return {"gates": [], "passed_count": 0, "total": 0, "hyperliquid_live_allowed": False}


def generational_status() -> dict[str, Any]:
    wallet = wallet_status()
    liq = liquidation_events()
    rewards = rewards_events()
    funding = funding_events()
    gates = oos_gates()
    perp = perp_results()

    morpho_logs_fresh = bool(liq["scans"])
    rewards_fresh = bool(rewards["scans"])
    funding_fresh = bool(funding["scans"])

    oos_pass = gates.get("hyperliquid_live_allowed", False)
    passed_gates = gates.get("passed_count", 0)
    total_gates = gates.get("total", 0)

    top_reward = rewards["opportunities"][0] if rewards["opportunities"] else None
    top_funding = funding["signals"][0] if funding["signals"] else None

    checks = {
        "morpho_monitoring": morpho_logs_fresh,
        "rewards_scanner": rewards_fresh,
        "funding_scanner": funding_fresh,
        "burner_wallet": bool(wallet.get("address")),
        "private_key_configured": wallet.get("privateKeyConfigured", False),
        "executor_deployed": wallet.get("executorDeployed", False),
        "wallet_funded": wallet.get("funded", False),
        "oos_gate_passed": oos_pass,
        "perp_backtests": len(perp) >= 3,
        "flash_loan_env": _flash_loan_configured(),
    }

    score = sum(10 for v in checks.values() if v)

    allocation = {
        "gas_reserve_usd": 50,
        "morpho_supply_usd": 150 if top_reward else 0,
        "hyperliquid_micro_usd": 80 if oos_pass else 0,
        "liquidation_gas_usd": 50 if wallet.get("funded") else 0,
        "reserve_usd": max(0, 500 - 50 - (150 if top_reward else 0) - (80 if oos_pass else 0) - (50 if wallet.get("funded") else 0)),
    }

    lanes = [
        {
            "id": "morpho_observe",
            "name": "Morpho liquidation watch",
            "status": "active" if morpho_logs_fresh else "idle",
            "detail": f"{len(liq['scans'])} chain scans logged",
        },
        {
            "id": "morpho_execute",
            "name": "Morpho executor (flash loan)",
            "status": "ready" if wallet.get("executorDeployed") and _flash_loan_configured()
            else "observe" if wallet.get("privateKeyConfigured") else "blocked",
            "detail": "USE_MORPHO_FLASH_LOAN=1 when funded" if _flash_loan_configured() else "Set flash loan env flag",
        },
        {
            "id": "morpho_rewards",
            "name": "Morpho supply rewards",
            "status": "active" if rewards_fresh else "idle",
            "detail": f"Top APR {top_reward['totalApr'] * 100:.1f}%" if top_reward else "Start rewards scanner",
        },
        {
            "id": "hl_funding",
            "name": "Hyperliquid funding arb",
            "status": "signal" if top_funding and abs(top_funding.get("fundingAprPct", 0)) >= 5 else "watch",
            "detail": f"{top_funding['asset']} {top_funding['fundingAprPct']:+.1f}% APR" if top_funding else "Start funding scanner",
        },
        {
            "id": "perp_oos",
            "name": "Perp paper → live gate",
            "status": "passed" if oos_pass else "blocked",
            "detail": f"{passed_gates}/{total_gates} configs pass OOS" if total_gates else "Run: python run.py oos-gate",
        },
    ]

    return {
        "updatedAt": datetime.now(timezone.utc).isoformat(),
        "capitalReadyScore": score,
        "maxScore": len(checks) * 10,
        "phase": "generational_build" if score < 70 else "capital_ready_review",
        "seedCapitalUsd": 500,
        "checks": checks,
        "lanes": lanes,
        "allocation": allocation,
        "oosGates": gates,
        "topReward": top_reward,
        "topFunding": top_funding,
        "wallet": wallet,
    }


def _flash_loan_configured() -> bool:
    env = parse_env_file(PATHS["morpho_env"])
    if env.get("USE_MORPHO_FLASH_LOAN") == "1":
        return True
    return any(k.startswith("USE_MORPHO_FLASH_LOAN_") and v == "1" for k, v in env.items())


def hub_status() -> dict[str, Any]:
    liq = liquidation_events()
    perp = perp_results()
    wallet = wallet_status()
    return {
        "updatedAt": datetime.now(timezone.utc).isoformat(),
        "mode": "paper" if not wallet["funded"] else "funded-not-live",
        "perpRuns": len(perp),
        "liquidationScans": len(liq["scans"]),
        "liquidationOpportunities": len(liq["opportunities"]),
        "nearLiquidations": len(liq["watches"]),
        "wallet": wallet,
    }


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args: Any) -> None:
        pass

    def _send_json(self, data: Any, code: int = 200) -> None:
        body = json.dumps(data, default=str).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: Path) -> None:
        if not path.exists():
            self.send_error(404)
            return
        content = path.read_bytes()
        ctype = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]

        if path in ("/", "/index.html"):
            return self._send_file(DASHBOARD_DIR / "index.html")

        if path == "/api/status":
            return self._send_json(hub_status())
        if path == "/api/perp/results":
            return self._send_json(perp_results())
        if path == "/api/liquidation":
            return self._send_json(liquidation_events())
        if path == "/api/wallet":
            return self._send_json(wallet_status())
        if path == "/api/rewards":
            return self._send_json(rewards_events())
        if path == "/api/funding":
            return self._send_json(funding_events())
        if path == "/api/oos-gates":
            return self._send_json(oos_gates())
        if path == "/api/generational":
            return self._send_json(generational_status())

        m = re.match(r"^/api/perp/equity/([^/]+)$", path)
        if m:
            return self._send_json(perp_equity(m.group(1)))

        self.send_error(404)


def main() -> None:
    port = int(__import__("os").environ.get("HUB_PORT", "8791"))
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"Income hub dashboard → http://127.0.0.1:{port}")
    print("  Perp backtests + Morpho liquidation watch (Mac + Janet logs)")
    print("  Press Ctrl+C to stop")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()