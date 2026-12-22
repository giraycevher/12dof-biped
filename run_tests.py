"""Butun senaryolari penceresiz kosturur, sonuc tablosunu basar ve results/scenarios.md'ye yazar.

    python run_tests.py              # hepsi
    python run_tests.py --jobs 4
    python run_tests.py --only wbc   # sadece main_wbc.py senaryolari
"""
import argparse, os, re, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))

# (script, argumanlar, beklenen) beklenen: True = yurumeli, False = dusmesi bekleniyor
CASES = [
    ("main_walk.py", "", True),
    ("main_walk.py", "--push 5 --push-axis lat", True),
    ("main_walk.py", "--push 10 --push-axis lat", None),
    ("main_walk.py", "--push 15 --push-axis lat", None),
    ("main_walk.py", "--push 20 --push-axis lat", False),
    ("main_walk.py", "--push 15 --push-axis lat --no-dcm", False),
    ("main_walk.py", "--push 10 --push-axis fwd", None),
    ("main_wbc.py", "", True),
    ("main_wbc.py", "--stand", True),
    ("main_wbc.py", "--route turn", True),
    ("main_wbc.py", "--route spin", True),
    ("main_wbc.py", "--route square", True),
    ("main_wbc.py", "--route side", True),
    ("main_wbc.py", "--push 5 --push-axis lat", True),
    ("main_wbc.py", "--push 15 --push-axis lat", False),
    ("main_walk_terrain.py", "--rough 0.6", True),
    ("main_walk_terrain.py", "--rough 1.0", True),
    ("main_walk_terrain.py", "--rough 1.0 --seed 7", True),
    ("main_walk_terrain.py", "--rough 1.0 --blind", True),
    ("main_walk_terrain.py", "--rough 1.5", None),
    ("main_walk_terrain.py", "--rough 2.0", False),
]


def run(case):
    script, args, expect = case
    cmd = [sys.executable, os.path.join(HERE, script), "--headless", "--no-plot"] + args.split()
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=HERE,
                       env={**os.environ, "MUJOCO_GL": os.environ.get("MUJOCO_GL", "egl")})
    out = p.stdout
    g = lambda pat: (re.search(pat, out) or [None, "?"])[1]
    walked = "WALKED" in g(r"RESULT\s*: (.*)")
    return dict(script=script, args=args or "-", expect=expect, walked=walked,
                simt=g(r"sim time\s*: ([\d.]+) s"), dist=g(r"distance\s*: ([+\-\d.]+) m"),
                wall=time.time() - t0, rc=p.returncode)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--only", choices=["walk", "wbc", "terrain"])
    a = ap.parse_args()
    key = {"walk": "main_walk.py", "wbc": "main_wbc.py", "terrain": "main_walk_terrain.py"}
    cases = [c for c in CASES if not a.only or c[0] == key[a.only]]
    with ThreadPoolExecutor(a.jobs) as ex:
        res = list(ex.map(run, cases))

    rows = []
    for r in res:
        ok = "WALKED" if r["walked"] else "FELL"
        if r["expect"] is None:
            note = ""
        else:
            note = "as expected" if r["walked"] == r["expect"] else "NOT EXPECTED"
        rows.append((r["script"], r["args"], ok, r["simt"], r["dist"], note))
        print(f"{r['script']:22s} {r['args']:38s} {ok:7s} {r['simt']:>6s} s {r['dist']:>7s} m  {note}")

    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(os.path.join(HERE, "results", "scenarios.md"), "w") as f:
        f.write("| script | args | result | sim time [s] | distance [m] | note |\n")
        f.write("| --- | --- | --- | --- | --- | --- |\n")
        for row in rows:
            f.write("| " + " | ".join(f"`{x}`" if i < 2 else str(x) for i, x in enumerate(row)) + " |\n")
    n_bad = sum(r[-1] == "NOT EXPECTED" for r in rows)
    print(f"\n{len(rows)} senaryo, beklenmeyen: {n_bad}  -> results/scenarios.md")


if __name__ == "__main__":
    main()
