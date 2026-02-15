from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass

from src.cvrp_core import check_feasible, route_load, solution_cost
from src.cvrp_io import CVRPInstance


@dataclass
class SAConfig:
    init_temp: float = 1200.0
    min_temp: float = 0.1
    cooling: float = 0.997
    max_iters: int = 35000
    patience: int = 25000
    neighbor_samples: int = 4
    local_search_passes: int = 1
    time_limit_sec: float = 10.0
    seed: int = 42


@dataclass
class SolveResult:
    routes: list[list[int]]
    cost: int
    feasible: bool
    iterations: int
    elapsed_sec: float
    note: str = ""


def solve_cvrp_sa(instance: CVRPInstance, config: SAConfig) -> SolveResult:
    rng = random.Random(config.seed)
    start_t = time.perf_counter()

    current_routes = _build_initial_solution(instance, rng)
    current_routes, _ = _local_search(current_routes, instance, max_passes=max(0, config.local_search_passes))
    current_cost = solution_cost(current_routes, instance)
    best_routes = [r[:] for r in current_routes]
    best_cost = current_cost

    temp = config.init_temp
    no_improve = 0
    iterations = 0

    while iterations < config.max_iters:
        if time.perf_counter() - start_t >= config.time_limit_sec:
            break
        iterations += 1

        neighbor = _sample_neighbor(current_routes, instance, rng, max(1, config.neighbor_samples))
        if neighbor is None:
            continue
        candidate, candidate_cost = neighbor
        delta = candidate_cost - current_cost

        accept = delta <= 0 or rng.random() < math.exp(-delta / max(temp, 1e-9))
        if accept:
            current_routes = candidate
            current_cost = candidate_cost

        if current_cost < best_cost:
            improved_routes, improved_cost = _local_search(
                current_routes,
                instance,
                max_passes=max(0, config.local_search_passes),
            )
            if improved_cost < current_cost:
                current_routes = improved_routes
                current_cost = improved_cost
            best_cost = current_cost
            best_routes = [r[:] for r in current_routes]
            no_improve = 0
        else:
            no_improve += 1

        temp = max(config.min_temp, temp * config.cooling)
        if no_improve > 0 and no_improve % max(1000, config.patience // 4) == 0:
            # Reheat to escape deep local minima without full restart.
            temp = min(config.init_temp, temp * 1.8)
        if no_improve >= config.patience:
            break

    elapsed = time.perf_counter() - start_t
    feasible, note = check_feasible(best_routes, instance)
    return SolveResult(
        routes=best_routes,
        cost=best_cost,
        feasible=feasible,
        iterations=iterations,
        elapsed_sec=elapsed,
        note=note,
    )


def _build_initial_solution(instance: CVRPInstance, rng: random.Random, max_tries: int = 300) -> list[list[int]]:
    customers = [node for node in range(1, instance.n + 1) if node != instance.depot]

    orders: list[list[int]] = []
    depot = instance.depot
    dist = instance.distance
    orders.append(sorted(customers, key=lambda c: instance.demands[c], reverse=True))
    orders.append(sorted(customers, key=lambda c: dist[depot][c], reverse=True))
    orders.append(sorted(customers, key=lambda c: dist[depot][c]))

    random_tries = max(10, max_tries)
    for _ in range(random_tries):
        order = customers[:]
        rng.shuffle(order)
        orders.append(order)

    best_routes: list[list[int]] | None = None
    best_cost = math.inf
    for order in orders:
        routes = _construct_from_order(order, instance)
        if routes is None:
            continue
        cost = solution_cost(routes, instance)
        if cost < best_cost:
            best_cost = cost
            best_routes = routes

    if best_routes is not None:
        return best_routes

    raise RuntimeError(f"Failed to build initial feasible solution for {instance.name}")


def _construct_from_order(order: list[int], instance: CVRPInstance) -> list[list[int]] | None:
    routes: list[list[int]] = []
    loads: list[int] = []

    for cust in order:
        demand = instance.demands[cust]
        best = None
        best_delta = None

        for ridx, route in enumerate(routes):
            if loads[ridx] + demand > instance.capacity:
                continue
            for pos in range(len(route) + 1):
                delta = _insertion_delta(route, pos, cust, instance)
                if best_delta is None or delta < best_delta:
                    best_delta = delta
                    best = (ridx, pos)

        if best is None and len(routes) < instance.k and demand <= instance.capacity:
            routes.append([cust])
            loads.append(demand)
            continue

        if best is None:
            return None

        ridx, pos = best
        routes[ridx].insert(pos, cust)
        loads[ridx] += demand

    return [r for r in routes if r]


def _insertion_delta(route: list[int], pos: int, cust: int, instance: CVRPInstance) -> int:
    depot = instance.depot
    dist = instance.distance
    prev_node = depot if pos == 0 else route[pos - 1]
    next_node = depot if pos == len(route) else route[pos]
    return dist[prev_node][cust] + dist[cust][next_node] - dist[prev_node][next_node]


def _random_neighbor(routes: list[list[int]], instance: CVRPInstance, rng: random.Random) -> list[list[int]] | None:
    moves = ["relocate", "swap", "two_opt"]
    for _ in range(20):
        move = rng.choice(moves)
        candidate = [r[:] for r in routes]
        if move == "relocate" and _apply_relocate(candidate, instance, rng):
            return [r for r in candidate if r]
        if move == "swap" and _apply_swap(candidate, instance, rng):
            return [r for r in candidate if r]
        if move == "two_opt" and _apply_two_opt(candidate, rng):
            return candidate
    return None


def _sample_neighbor(
    routes: list[list[int]],
    instance: CVRPInstance,
    rng: random.Random,
    samples: int,
) -> tuple[list[list[int]], int] | None:
    best_candidate = None
    best_cost = math.inf
    for _ in range(samples):
        candidate = _random_neighbor(routes, instance, rng)
        if candidate is None:
            continue
        cost = solution_cost(candidate, instance)
        if cost < best_cost:
            best_cost = cost
            best_candidate = candidate
    if best_candidate is None:
        return None
    return best_candidate, int(best_cost)


def _apply_relocate(routes: list[list[int]], instance: CVRPInstance, rng: random.Random) -> bool:
    non_empty = [i for i, r in enumerate(routes) if r]
    if not non_empty:
        return False
    src_idx = rng.choice(non_empty)
    src_route = routes[src_idx]
    src_pos = rng.randrange(len(src_route))
    node = src_route.pop(src_pos)

    target_indexes = list(range(len(routes)))
    if len(routes) < instance.k:
        routes.append([])
        target_indexes.append(len(routes) - 1)
    tgt_idx = rng.choice(target_indexes)
    tgt_route = routes[tgt_idx]

    if src_idx != tgt_idx:
        tgt_load = route_load(tgt_route, instance.demands)
        if tgt_load + instance.demands[node] > instance.capacity:
            src_route.insert(src_pos, node)
            if not routes[-1]:
                routes.pop()
            return False

    insert_pos = rng.randrange(len(tgt_route) + 1)
    tgt_route.insert(insert_pos, node)
    if src_idx < len(routes) and not routes[src_idx]:
        routes.pop(src_idx)
    return True


def _apply_swap(routes: list[list[int]], instance: CVRPInstance, rng: random.Random) -> bool:
    non_empty = [i for i, r in enumerate(routes) if r]
    if len(non_empty) < 1:
        return False
    i = rng.choice(non_empty)
    j = rng.choice(non_empty)
    route_i = routes[i]
    route_j = routes[j]
    pos_i = rng.randrange(len(route_i))
    pos_j = rng.randrange(len(route_j))
    node_i = route_i[pos_i]
    node_j = route_j[pos_j]
    if i == j and pos_i == pos_j:
        return False

    if i != j:
        load_i = route_load(route_i, instance.demands)
        load_j = route_load(route_j, instance.demands)
        new_i = load_i - instance.demands[node_i] + instance.demands[node_j]
        new_j = load_j - instance.demands[node_j] + instance.demands[node_i]
        if new_i > instance.capacity or new_j > instance.capacity:
            return False

    route_i[pos_i], route_j[pos_j] = route_j[pos_j], route_i[pos_i]
    return True


def _apply_two_opt(routes: list[list[int]], rng: random.Random) -> bool:
    eligible = [idx for idx, r in enumerate(routes) if len(r) >= 4]
    if not eligible:
        return False
    idx = rng.choice(eligible)
    route = routes[idx]
    i = rng.randrange(0, len(route) - 2)
    j = rng.randrange(i + 2, len(route))
    route[i:j] = reversed(route[i:j])
    return True


def _local_search(routes: list[list[int]], instance: CVRPInstance, max_passes: int = 1) -> tuple[list[list[int]], int]:
    if max_passes <= 0:
        return routes, solution_cost(routes, instance)

    best = [r[:] for r in routes]
    best_cost = solution_cost(best, instance)

    for _ in range(max_passes):
        improved = False

        candidate = _best_two_opt(best, instance)
        if candidate is not None:
            c_routes, c_cost = candidate
            if c_cost < best_cost:
                best, best_cost = c_routes, c_cost
                improved = True

        candidate = _best_relocate(best, instance)
        if candidate is not None:
            c_routes, c_cost = candidate
            if c_cost < best_cost:
                best, best_cost = c_routes, c_cost
                improved = True

        candidate = _best_swap(best, instance)
        if candidate is not None:
            c_routes, c_cost = candidate
            if c_cost < best_cost:
                best, best_cost = c_routes, c_cost
                improved = True

        if not improved:
            break

    return best, best_cost


def _best_two_opt(routes: list[list[int]], instance: CVRPInstance) -> tuple[list[list[int]], int] | None:
    base_cost = solution_cost(routes, instance)
    best_cost = base_cost
    best_routes = None

    for ridx, route in enumerate(routes):
        if len(route) < 4:
            continue
        for i in range(0, len(route) - 2):
            for j in range(i + 2, len(route) + 1):
                cand = [r[:] for r in routes]
                cand[ridx][i:j] = reversed(cand[ridx][i:j])
                c_cost = solution_cost(cand, instance)
                if c_cost < best_cost:
                    best_cost = c_cost
                    best_routes = cand

    if best_routes is None:
        return None
    return [r for r in best_routes if r], best_cost


def _best_relocate(routes: list[list[int]], instance: CVRPInstance) -> tuple[list[list[int]], int] | None:
    base_cost = solution_cost(routes, instance)
    best_cost = base_cost
    best_routes = None
    route_loads = [route_load(r, instance.demands) for r in routes]

    for i, r_from in enumerate(routes):
        for pos, node in enumerate(r_from):
            demand = instance.demands[node]
            for j, r_to in enumerate(routes):
                if i != j and route_loads[j] + demand > instance.capacity:
                    continue
                for ins in range(len(r_to) + 1):
                    if i == j and (ins == pos or ins == pos + 1):
                        continue
                    cand = [r[:] for r in routes]
                    moved = cand[i].pop(pos)
                    if i == j and ins > pos:
                        ins -= 1
                    cand[j].insert(ins, moved)
                    cand = [r for r in cand if r]
                    c_cost = solution_cost(cand, instance)
                    if c_cost < best_cost:
                        best_cost = c_cost
                        best_routes = cand

    if best_routes is None:
        return None
    return best_routes, best_cost


def _best_swap(routes: list[list[int]], instance: CVRPInstance) -> tuple[list[list[int]], int] | None:
    base_cost = solution_cost(routes, instance)
    best_cost = base_cost
    best_routes = None
    route_loads = [route_load(r, instance.demands) for r in routes]

    for i, r1 in enumerate(routes):
        for p1, n1 in enumerate(r1):
            d1 = instance.demands[n1]
            for j in range(i, len(routes)):
                r2 = routes[j]
                for p2, n2 in enumerate(r2):
                    if i == j and p1 >= p2:
                        continue
                    d2 = instance.demands[n2]

                    if i != j:
                        new_i = route_loads[i] - d1 + d2
                        new_j = route_loads[j] - d2 + d1
                        if new_i > instance.capacity or new_j > instance.capacity:
                            continue

                    cand = [r[:] for r in routes]
                    cand[i][p1], cand[j][p2] = cand[j][p2], cand[i][p1]
                    c_cost = solution_cost(cand, instance)
                    if c_cost < best_cost:
                        best_cost = c_cost
                        best_routes = cand

    if best_routes is None:
        return None
    return [r for r in best_routes if r], best_cost
