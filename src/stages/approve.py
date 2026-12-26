from __future__ import annotations

import argparse

from _common import config, st


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", choices=sorted(set(st.APPROVALS.values())), required=True)
    ap.add_argument("--note")
    ap.add_argument("--note-b64", help="UTF-8 note as base64 (used by env/prc.ps1)")
    a = ap.parse_args()
    if a.note_b64:
        import base64
        a.note = base64.b64decode(a.note_b64).decode("utf-8")
    if not a.note:
        ap.error("--note or --note-b64 is required")
    cfg = config.load()
    S = st.State(cfg["paths"]["state"], cfg["study_id"], cfg["protocol_version"])
    if a.gate == "E0_to_E1" and S.status("E0") != "TECH_PASS":
        raise st.GateError("E0 must be TECH_PASS before approving E1")
    S.approve(a.gate, by="user", note=a.note)
    print(f"approved {a.gate}: {a.note}")


if __name__ == "__main__":
    main()
