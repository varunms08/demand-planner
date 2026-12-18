import pulp

plants = ["P1", "P2"]
whs = ["W1", "W2", "W3"]
cost = {("P1","W1"): 4, ("P1","W2"): 6, ("P1","W3"): 9,
        ("P2","W1"): 5, ("P2","W2"): 3, ("P2","W3"): 7}

def solve(cap, demand, label):
    m = pulp.LpProblem("replenishment", pulp.LpMinimize)
    x = {(p, w): pulp.LpVariable(f"x_{p}_{w}", lowBound=0) for (p, w) in cost}
    m += pulp.lpSum(cost[k] * x[k] for k in cost)
    for p in plants:
        m += pulp.lpSum(x[p, w] for w in whs) <= cap[p], f"cap_{p}"
    for w in whs:
        m += pulp.lpSum(x[p, w] for p in plants) >= demand[w], f"dem_{w}"
    m.solve(pulp.PULP_CBC_CMD(msg=0))

    print(f"\n=== {label} ===")
    print("Status:", pulp.LpStatus[m.status])
    if m.status != 1:
        print(f"Total capacity {sum(cap.values())} vs total demand {sum(demand.values())}")
        return
    print("Total cost:", pulp.value(m.objective))
    for k in cost:
        if x[k].value() > 0:
            print(f"  ship {x[k].value():.0f} from {k[0]} to {k[1]}")
    for name, c in m.constraints.items():
        print(f"  {name}: slack {c.slack:.0f}, shadow price {c.pi:.1f}")

if __name__ == "__main__":
    demand = {"W1": 300, "W2": 350, "W3": 200}
    solve({"P1": 500, "P2": 400}, demand, "Base case")
    solve({"P1": 500, "P2": 360}, demand, "P2 capacity cut by 10%")
    solve({"P1": 500, "P2": 300}, demand, "Infeasible: capacity below demand")