import sys, time
T0 = time.time()
sys.path.append("/home/lucas_coimbra/ship/puc-rio/.venv/lib/python3.14/site-packages")
from pyvrp import Model, read
from pyvrp.stop import MaxRuntime
path, t, seed = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
data = read(path, round_func="round")
data = data.replace(vehicle_types=[data.vehicle_type(0).replace(fixed_cost=10**7)])
m = Model.from_data(data)
res = m.solve(MaxRuntime(max(1, t * 0.95 - (time.time() - T0))), seed=seed, display=False)
print("feasible", res.is_feasible(), "it", res.num_iterations, file=sys.stderr)
k = 0
for r in res.best.routes():
    c = [a.idx + 1 for a in r if a.is_client()]
    if c:
        k += 1
        print(f"Route #{k}:", *c)
print("Cost", res.best.distance())
