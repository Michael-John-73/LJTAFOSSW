from __future__ import annotations

import json
from pathlib import Path

from _common import config, st


def main() -> None:
    cfg = config.load()
    p = Path(cfg["paths"]["state"]) / "experiment_state.json"
    if not p.exists():
        print("experiment_state.json not created yet (run E0 --part prepare)")
        return
    s = json.loads(p.read_text(encoding="utf-8"))
    print(f"study {s['study_id']}  protocol {s['protocol_version']}")
    for k in st.STAGES:
        r = s["stage_results"][k]
        print(f"  {k:5s} {r['status']:15s} parts={r.get('parts', {})} {r.get('note', '')}")
    print(f"approvals: {list(s['approvals'])}  lock: {'yes' if s['lock'] else 'no'}  "
          f"test_accessed: {s['test_accessed']}")
    print(f"hypotheses: {s['hypotheses']}  allowed_next: {s.get('allowed_next')}")
    lock = Path(cfg["paths"]["state"]) / "stage.lock"
    if lock.exists():
        print(f"running: {lock.read_text(encoding='utf-8')}")
    for f in sorted(Path(cfg["paths"]["logs"]).glob("*.progress.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        eta = d.get("eta_s")
        print(f"  [{d['stage']}] {d['task']}: {d['done']}/{d['total']} "
              f"rate {d['rate_per_s']}/s 남음 {'-' if eta is None else f'{eta / 3600:.2f}h'} "
              f"완료 예정 {d.get('finish_at') or '-'}{' [일시정지]' if d.get('paused') else ''} ({d['updated']})")
    ctl = Path(cfg["paths"]["state"]) / "control.json"
    if ctl.exists() and json.loads(ctl.read_text(encoding="utf-8")).get("pause"):
        print("!! control.json: pause=true (재개: 'PRC 재개' 작업)")


if __name__ == "__main__":
    main()
