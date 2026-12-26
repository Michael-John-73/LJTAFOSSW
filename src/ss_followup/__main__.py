"""We run the follow-up protocol one stage at a time."""
from __future__ import annotations

import argparse
import base64
import importlib
import json
import time

from .common import DEFAULT_ROOT, STAGES, Run, write_json

DISPATCH = {
    "design": ("protocol", "main"),
    "historical": ("historical", "main"),
    "dev-controls": ("devdiag", "main"),
    "plan-data": ("data", "plan_main"),
    "make-data": ("data", "make_main"),
    "calibrate": ("calib", "main"),
    "lock": ("evaluate", "lock_main"),
    "score": ("evaluate", "score_main"),
    "fit-explainer": ("h2f", "fit_main"),
    "lock-explainer": ("h2f", "lock_main"),
    "score-h2": ("h2f", "score_main"),
    "report": ("report", "main"),
    "alt-c3r": ("alt", "c3r_main"),
    "alt-c45r": ("alt", "c45r_main"),
}
CONTROL = ("pause", "resume", "set", "unset", "show", "status")


def parser() -> argparse.ArgumentParser:
    com = argparse.ArgumentParser(add_help=False)
    com.add_argument("--project-root", default=DEFAULT_ROOT)
    com.add_argument("--run-id", default=None)
    com.add_argument("--protocol", default=None)
    com.add_argument("--fresh-caption-manifest", default=None)
    ap = argparse.ArgumentParser(prog="ss_followup", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.set_defaults(part=None, limit=None, confirm=False, reuse=False, key=None, value=None, why="", why_b64=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in DISPATCH:
        p = sub.add_parser(name, parents=[com])
        if name == "make-data":
            p.add_argument("--part", required=True,
                           help="manifests | latents | decode | features | seal")
            p.add_argument("--limit", default=None, help="measured probe of N items (no --confirm needed)")
            p.add_argument("--max-hours", type=float, default=None,
                           help="latents/decode duration per invocation, up to 6 hours (default 6)")
        if name in ("make-data", "alt-c3r", "alt-c45r"):
            p.add_argument("--confirm", action="store_true",
                           help="authorize this invocation; make-data latents/decode stop at the time slice")
        if name == "dev-controls":
            p.add_argument("--reuse", action="store_true", help="keep finished dev/*.json parts")
    for name in CONTROL:
        p = sub.add_parser(name, parents=[com])
        if name in ("set", "unset"):
            p.add_argument("key")
            if name == "set":
                p.add_argument("value")
        p.add_argument("--why", default="")
        p.add_argument("--why-b64", default=None, help="UTF-8 reason as base64 (used by env/prc.ps1)")
    return ap


def control(a) -> None:
    from prc_ss import live
    run = Run(a.project_root, a.run_id, a.protocol)
    if a.why_b64:
        a.why = base64.b64decode(a.why_b64).decode("utf-8")
    now = time.strftime("%Y-%m-%dT%H:%M:%S")
    sd = run.d("state")
    if a.cmd in ("pause", "resume"):
        write_json(run.control_path, {"pause": a.cmd == "pause", "time": now, "why": a.why})
        print(f"{a.cmd}: {run.control_path}")
        return
    if a.cmd == "status":
        for s in STAGES:
            r = run.statuses()["stages"].get(s, {"status": "PLANNED"})
            print(f"  {s:15s} {r.get('status', 'PLANNED'):9s} {r.get('time', '')} {str(r.get('note', ''))[:100]}")
        return
    p = sd / live.FILE
    cur = json.loads(p.read_text(encoding="utf-8")).get("values", {}) if p.exists() else {}
    if a.cmd == "show":
        print("control:", run.control_path.read_text(encoding="utf-8") if run.control_path.exists() else "{}")
        print("live overrides:", json.dumps(cur, ensure_ascii=False))
        for k, (_, _, d) in live.KEYS.items():
            print(f"  {k:24s} {d}")
        return
    if not a.why:
        raise SystemExit("--why (reason) is required for set/unset")
    new = dict(cur)
    if a.cmd == "set":
        new[a.key] = live.parse(a.key, a.value)
    else:
        if a.key not in live.KEYS:
            raise SystemExit(f"unknown key {a.key}; allowed: {', '.join(live.KEYS)}")
        new.pop(a.key, None)
    write_json(p, {"values": new, "updated": now})
    rec = {"time": now, "cmd": a.cmd, "key": a.key, "old": cur.get(a.key, "default"),
           "new": new.get(a.key, "default"), "why": a.why, "by": "user"}
    with open(sd / "changes.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"{a.cmd} {a.key}: {rec['old']} -> {rec['new']} (applies from the next step of running alt training; "
          "models already saved keep their settings)")


def main() -> None:
    a = parser().parse_args()
    if a.cmd in CONTROL:
        control(a)
        return
    mod, fn = DISPATCH[a.cmd]
    getattr(importlib.import_module(f"ss_followup.{mod}"), fn)(a)


if __name__ == "__main__":
    main()
