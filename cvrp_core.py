from __future__ import annotations

from src.cvrp_io import CVRPInstance


def route_load(route: list[int], demands: list[int]) -> int:
    return sum(demands[node] for node in route)


def route_cost(route: list[int], distance: list[list[int]], depot: int = 1) -> int:
    if not route:
        return 0
    total = distance[depot][route[0]]
    for i in range(len(route) - 1):
        total += distance[route[i]][route[i + 1]]
    total += distance[route[-1]][depot]
    return total


def solution_cost(routes: list[list[int]], instance: CVRPInstance) -> int:
    return sum(route_cost(route, instance.distance, instance.depot) for route in routes)


def check_feasible(routes: list[list[int]], instance: CVRPInstance) -> tuple[bool, str]:
    if len(routes) > instance.k:
        return False, f"Too many routes: {len(routes)} > k={instance.k}"

    seen: set[int] = set()
    for idx, route in enumerate(routes, start=1):
        load = route_load(route, instance.demands)
        if load > instance.capacity:
            return False, f"Route {idx} capacity violation: {load} > {instance.capacity}"
        for node in route:
            if node == instance.depot:
                return False, f"Depot appears inside route {idx}"
            if node in seen:
                return False, f"Customer {node} visited more than once"
            seen.add(node)

    expected = {node for node in range(1, instance.n + 1) if node != instance.depot}
    if seen != expected:
        missing = sorted(expected - seen)
        extra = sorted(seen - expected)
        return False, f"Mismatch visits. Missing={missing[:10]} Extra={extra[:10]}"

    return True, "ok"
