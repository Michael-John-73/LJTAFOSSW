from __future__ import annotations

import argparse
import base64
import json
import os
import time
from pathlib import Path

from _common import config, st

from prc_ss import live


def _write(p: Path, obj: dict) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, p)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pause", "resume", "set", "unset", "show"])
    ap.add_argument("key", nargs="?")
    ap.add_argument("value", nargs="?")
    ap.add_argument("--why", default="")
    ap.add_argument("--why-b64", help="UTF-8 reason as base64 (used by env/prc.ps1)")
    a = ap.parse_args()
    if a.why_b64:
        a.why = base64.b64decode(a.why_b64).decode("utf-8")
    cfg = config.load()
    sd = Path(cfg["paths"]["state"])
    now = time.strftime("%Y-%m-%dT%H:%M:%S")

    if a.cmd in ("pause", "resume"):
        _write(sd / "control.json", {"pause": a.cmd == "pause", "time": now, "why": a.why})
        print(f"{a.cmd}: {sd / 'control.json'}")
        return

    p = sd / live.FILE
    cur = json.loads(p.read_text(encoding="utf-8")).get("values", {}) if p.exists() else {}
    if a.cmd == "show":
        ctl = sd / "control.json"
        print("control:", ctl.read_text(encoding="utf-8") if ctl.exists() else "{}")
        print("live overrides:", json.dumps(cur, ensure_ascii=False))
        for k, (_, _, d) in live.KEYS.items():
            print(f"  {k:24s} {d}")
        return

    if not a.key or (a.cmd == "set" and a.value is None):
        ap.error(f"{a.cmd} needs KEY{' VALUE' if a.cmd == 'set' else ''}")
    if a.key not in live.KEYS:
        ap.error(f"unknown key {a.key}; allowed: {', '.join(live.KEYS)}")
    if not a.why:
        ap.error("--why (reason) is required for set/unset")
    S = st.State(sd, cfg["study_id"], cfg["protocol_version"])
    if S.s["lock"] is not None:
        raise st.GateError("LOCK is set: judge settings are frozen (no change after LOCK)")
    new = dict(cur)
    if a.cmd == "set":
        new[a.key] = live.parse(a.key, a.value)
    else:
        new.pop(a.key, None)
    _write(p, {"values": new, "updated": now})
    S.change(f"E3 live setting {a.cmd} {a.key}: {cur.get(a.key, 'default')} -> "
             f"{new.get(a.key, 'default')} (E3 status {S.status('E3')})", a.why, by="user")
    print(f"{a.cmd} {a.key}: {cur.get(a.key, 'default')} -> {new.get(a.key, 'default')}")
    if S.status("E3") == "TECH_PASS":
        print("E3 has already completed. Existing models retain their original settings. "
              "New settings apply only to new training runs and subsequent evaluations.")


if __name__ == "__main__":
    main()
