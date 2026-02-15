from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass
class CVRPInstance:
    name: str
    set_id: str
    n: int
    k: int
    capacity: int
    demands: list[int]
    depot: int
    edge_weight_type: str
    distance: list[list[int]]


@dataclass
class ReferenceSolution:
    cost: float
    routes: list[list[int]]


def parse_instance_meta(name: str) -> tuple[str, int, int]:
    m = re.match(r"^([A-Z])-n(\d+)-k(\d+)$", name)
    if not m:
        raise ValueError(f"Unexpected instance name: {name}")
    return m.group(1), int(m.group(2)), int(m.group(3))


def parse_vrp(path: str | Path) -> CVRPInstance:
    path = Path(path)
    raw = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    headers: dict[str, str] = {}
    section = None
    node_coords: dict[int, tuple[float, float]] = {}
    demands: dict[int, int] = {}
    depot_nodes: list[int] = []
    edge_weight_values: list[int] = []

    for line in raw:
        if line in {
            "NODE_COORD_SECTION",
            "DEMAND_SECTION",
            "DEPOT_SECTION",
            "EDGE_WEIGHT_SECTION",
        }:
            section = line
            continue
        if line == "EOF":
            break

        if section is None:
            if ":" in line:
                key, value = line.split(":", 1)
                headers[key.strip()] = value.strip()
            continue

        if section == "NODE_COORD_SECTION":
            node, x, y = line.split()
            node_coords[int(node)] = (float(x), float(y))
        elif section == "DEMAND_SECTION":
            node, demand = line.split()
            demands[int(node)] = int(demand)
        elif section == "DEPOT_SECTION":
            node = int(line)
            if node != -1:
                depot_nodes.append(node)
        elif section == "EDGE_WEIGHT_SECTION":
            edge_weight_values.extend(int(v) for v in line.split())

    name = headers.get("NAME", path.stem)
    set_id, n_from_name, k = parse_instance_meta(name)
    n = int(headers["DIMENSION"])
    if n != n_from_name:
        raise ValueError(f"Mismatch between name and DIMENSION for {name}: {n_from_name} vs {n}")

    capacity = int(headers["CAPACITY"])
    edge_weight_type = headers["EDGE_WEIGHT_TYPE"]
    depot = depot_nodes[0] if depot_nodes else 1

    demand_list = [0] * (n + 1)
    for i in range(1, n + 1):
        demand_list[i] = demands.get(i, 0)

    if edge_weight_type == "EUC_2D":
        distance = _build_euclidean_matrix(n, node_coords)
    elif edge_weight_type == "EXPLICIT":
        fmt = headers.get("EDGE_WEIGHT_FORMAT", "")
        if fmt != "LOWER_ROW":
            raise ValueError(f"Unsupported EDGE_WEIGHT_FORMAT={fmt} in {path}")
        distance = _build_lower_row_matrix(n, edge_weight_values)
    else:
        raise ValueError(f"Unsupported EDGE_WEIGHT_TYPE={edge_weight_type} in {path}")

    return CVRPInstance(
        name=name,
        set_id=set_id,
        n=n,
        k=k,
        capacity=capacity,
        demands=demand_list,
        depot=depot,
        edge_weight_type=edge_weight_type,
        distance=distance,
    )


def parse_sol(path: str | Path) -> ReferenceSolution:
    path = Path(path)
    routes: list[list[int]] = []
    cost = None
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("Route #"):
            _, route_text = line.split(":", 1)
            route = [int(x) for x in route_text.strip().split()] if route_text.strip() else []
            routes.append(route)
        elif line.lower().startswith("cost"):
            _, value = line.split(maxsplit=1)
            cost = float(value)
    if cost is None:
        raise ValueError(f"Could not parse cost from {path}")
    return ReferenceSolution(cost=cost, routes=routes)


def _build_euclidean_matrix(n: int, coords: dict[int, tuple[float, float]]) -> list[list[int]]:
    dist = [[0] * (n + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        xi, yi = coords[i]
        for j in range(i + 1, n + 1):
            xj, yj = coords[j]
            d = int(math.hypot(xi - xj, yi - yj) + 0.5)
            dist[i][j] = d
            dist[j][i] = d
    return dist


def _build_lower_row_matrix(n: int, values: list[int]) -> list[list[int]]:
    required = n * (n - 1) // 2
    if len(values) != required:
        raise ValueError(f"LOWER_ROW has {len(values)} entries, expected {required}")
    dist = [[0] * (n + 1) for _ in range(n + 1)]
    idx = 0
    for i in range(2, n + 1):
        for j in range(1, i):
            d = values[idx]
            idx += 1
            dist[i][j] = d
            dist[j][i] = d
    return dist
