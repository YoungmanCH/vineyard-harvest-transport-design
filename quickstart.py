"""Run one small field in the simulator and compare it with the mathematical model.  usage: uv run python quickstart.py"""
import dataclasses
import sys

import pandas as pd

import pick6 as P
import run_final_a as A


def main() -> None:
    sys.path.insert(0, "model")
    import model as M

    farm = A.Farm("fit", 40.0, 50.0, "vsp", 2.5, 1.0, 3.5)          # width [m], row length [m], training, row spacing [m], yield factor, picking rate [20-kg crates/h]
    print(f"field {farm.W:g} x {farm.H:g} m, {farm.training}, picking rate {farm.rate} crates/h")
    # simulator time is one run, corrected for the randomly drawn average picking speed of the crew
    for way, robots in (("self1", 0), ("handcart", 0), ("hand", 1), ("hand", 2), ("mech", 1), ("mech", 2)):
        design = A.Design(way, "kg20", 4, robots, "corner"); var = A.Var("compare")
        row = A.run_one(0, farm, design, var)
        keys = dict(dataclasses.asdict(farm), **dataclasses.asdict(design), kappa=var.kappa, body=var.body, speed=A.SPEED, mech_s=A.MECH_S, walk=0.0, u=A.U)
        hours = M.model(M.geo(pd.DataFrame([keys])))[0] / 3600
        print(f"{way:9s} pickers 4  robots {robots}   simulator {P.fair_hours(P.of_record(row)):5.2f} h   model {hours:5.2f} h")


if __name__ == "__main__":
    main()
