from __future__ import annotations
from types import SimpleNamespace
import random
import numpy as np
import pandas as pd
CHINA,USA,RESERVOIR=156,842,-1
def select_products(
    aggregates: pd.DataFrame,
    treatment: pd.DataFrame,
    top_products: int,
) -> pd.DataFrame:
    development = aggregates.loc[aggregates["year"] <= 2017].copy()
    if int(development["year"].max()) > 2017:
        raise AssertionError("Selection accessed a post-2017 aggregate")
    if "treated" in treatment:
        treated_indicator = treatment["treated"].fillna(0).astype(int)
    elif "treated_hts8_count" in treatment:
        treated_indicator = (
            treatment["treated_hts8_count"].fillna(0).astype(float) > 0
        ).astype(int)
    else:
        treated_indicator = (
            treatment["max_annualized_rate"].fillna(0).astype(float) > 0
        ).astype(int)
    eligible = set(
        treatment.loc[
            (treatment["year"] == 2018)
            & (treated_indicator == 1),
            "hs6",
        ].astype(int)
    )
    development = development.loc[development["hs6"].isin(eligible)]
    features = (
        development.groupby("hs6", as_index=False)
        .agg(
            mean_china_non_us_destinations=(
                "china_alt_destination_count",
                "mean",
            ),
            mean_alternative_us_suppliers=(
                "alt_us_supplier_count",
                "mean",
            ),
            mean_direct_china_us_value=(
                "direct_china_us_value",
                "mean",
            ),
        )
    )
    features["relation_breadth"] = features[
        [
            "mean_china_non_us_destinations",
            "mean_alternative_us_suppliers",
        ]
    ].min(axis=1)
    selected = (
        features.loc[features["mean_direct_china_us_value"] > 0]
        .sort_values(
            ["relation_breadth", "mean_direct_china_us_value", "hs6"],
            ascending=[False, False, True],
        )
        .head(top_products)
        .reset_index(drop=True)
    )
    if len(selected) != top_products:
        raise RuntimeError(
            f"Requested {top_products} products but selected {len(selected)}"
        )
    selected["selection_rank"] = range(1, len(selected) + 1)
    return selected
def select_country_universe(
    frame: pd.DataFrame,
    train_years: Sequence[int],
    width: int,
) -> Tuple[int, ...]:
    training = frame.loc[
        frame["year"].isin(train_years)
        & (frame["i"] != RESERVOIR)
        & (frame["j"] != RESERVOIR)
    ]
    scores: Dict[int, float] = {}
    for row in training[["i", "j", "value"]].itertuples(index=False):
        origin = int(row.i)
        destination = int(row.j)
        value = float(row.value)
        if origin == CHINA and destination not in {CHINA, USA}:
            scores[destination] = scores.get(destination, 0.0) + value
        if destination == USA and origin not in {CHINA, USA}:
            scores[origin] = scores.get(origin, 0.0) + value
    ranked = [
        country
        for country, _ in sorted(
            scores.items(), key=lambda item: (-item[1], item[0])
        )
    ]
    selected = [CHINA, USA] + ranked[: max(0, width - 2)]
    if len(selected) < width:
        all_countries = sorted(
            (
                set(training["i"].astype(int))
                | set(training["j"].astype(int))
            )
            - {RESERVOIR, CHINA, USA}
        )
        for country in all_countries:
            if country not in selected:
                selected.append(country)
            if len(selected) == width:
                break
    return tuple(selected)

def product_scale(
    frame: pd.DataFrame, train_years: Sequence[int]
) -> float:
    totals = (
        frame.loc[frame["year"].isin(train_years)]
        .groupby("year")["full_product_value"]
        .max()
    )
    value = float(totals.median()) if not totals.empty else 1.0
    return max(value / 100.0, 1e-6)

def relation_statistics(
    frame: pd.DataFrame,
    train_years: Sequence[int],
    countries: Sequence[int],
) -> pd.DataFrame:
    country_set = set(countries)
    training = frame.loc[
        frame["year"].isin(train_years)
        & frame["i"].isin(country_set)
        & frame["j"].isin(country_set)
        & (frame["i"] != frame["j"])
    ].copy()
    expected_years = len(train_years)
    grouped = (
        training.groupby(["i", "j"], as_index=False)
        .agg(
            active_years=("active", "sum"),
            positive_mean=(
                "value",
                lambda values: float(
                    np.mean([value for value in values if value > 0])
                )
                if np.any(np.asarray(values) > 0)
                else 0.0,
            ),
        )
    )
    grouped["observed_years"] = expected_years
    grouped["activation_probability"] = (
        grouped["active_years"] + 1.0
    ) / (expected_years + 2.0)
    return grouped

def build_training_instance(
    frame: pd.DataFrame,
    config: Mapping[str, object],
) -> Tuple[object, Dict[int, int], float, Set[Tuple[int, int]]]:
    train_years = [int(year) for year in config["train_years"]]
    countries = select_country_universe(
        frame, train_years, int(config["country_width"])
    )
    country_to_index = {
        country: index for index, country in enumerate(countries)
    }
    width = len(countries)
    horizon = int(config["network_hops"])
    if horizon < 2:
        raise ValueError("Real relation-flow backtest requires at least 2 hops")
    source = width * (horizon + 1)
    sink = source + 1
    scale = product_scale(frame, train_years)
    stats = relation_statistics(frame, train_years, countries)
    stable_min = int(config["stable_min_active_years"])
    direct_survival = float(config["direct_china_us_survival"])

    def node(layer: int, country_index: int) -> int:
        return layer * width + country_index

    training = frame.loc[
        frame["year"].isin(train_years)
        & frame["i"].isin(countries)
        & frame["j"].isin(countries)
    ]
    china_exports = (
        training.loc[training["i"] == CHINA]
        .groupby("year")["value"]
        .sum()
    )
    us_imports = (
        training.loc[training["j"] == USA]
        .groupby("year")["value"]
        .sum()
    )
    source_capacity = max(float(china_exports.median()) / scale, 1e-6)
    sink_capacity = max(float(us_imports.median()) / scale, 1e-6)
    holdover_capacity = max(source_capacity, sink_capacity)

    base: Dict[Edge, float] = {
        (source, node(0, country_to_index[CHINA])): source_capacity,
        (node(horizon, country_to_index[USA]), sink): sink_capacity,
    }
    for layer in range(horizon):
        for country_index in range(width):
            base[(node(layer, country_index), node(layer + 1, country_index))] = (
                holdover_capacity
            )

    candidates: Dict[Edge, float] = {}
    owners: Dict[Edge, int] = {}
    probabilities: Dict[Edge, float] = {}
    stable_relations: Set[Tuple[int, int]] = set()
    for row in stats.itertuples(index=False):
        origin = int(row.i)
        destination = int(row.j)
        if origin not in country_to_index or destination not in country_to_index:
            continue
        capacity = float(row.positive_mean) / scale
        if capacity <= 0:
            continue
        if origin == CHINA and destination == USA:
            capacity *= direct_survival
        origin_index = country_to_index[origin]
        destination_index = country_to_index[destination]
        # US-facing import capacity is background infrastructure. Relations
        # into any other foreign market require selecting that destination as
        # a partner action, even when the historical relation is stable.
        if (
            destination == USA
            and int(row.active_years) >= stable_min
        ):
            stable_relations.add((origin, destination))
            for layer in range(horizon):
                edge = (
                    node(layer, origin_index),
                    node(layer + 1, destination_index),
                )
                base[edge] = base.get(edge, 0.0) + capacity
        elif int(row.active_years) > 0 and destination not in {CHINA, USA}:
            for layer in range(horizon):
                edge = (
                    node(layer, origin_index),
                    node(layer + 1, destination_index),
                )
                candidates[edge] = capacity
                owners[edge] = destination_index
                probabilities[edge] = float(row.activation_probability)

    action_candidates = tuple(
        index
        for country, index in country_to_index.items()
        if country not in {CHINA, USA}
        and any(owner == index for owner in owners.values())
    )
    if len(action_candidates) < int(config["action_budget"]):
        raise ValueError("Insufficient candidate countries for action budget")
    instance = SimpleNamespace(
        width=width,
        horizon=horizon,
        source=source,
        sink=sink,
        base_capacity=base,
        candidate_capacity=candidates,
        candidate_owner=owners,
        activation_probability=probabilities,
        estimated_activation_probability=probabilities,
        action_candidates=action_candidates,
        shocked_country=-1,
    )
    return instance, country_to_index, scale, stable_relations

def build_actual_instance(
    frame: pd.DataFrame,
    year: int,
    training_instance,
    country_to_index: Mapping[int, int],
    scale: float,
    stable_relations: Set[Tuple[int, int]],
) -> Tuple[object, Dict[Edge, bool]]:
    width = int(training_instance.width)
    horizon = int(training_instance.horizon)
    source = int(training_instance.source)
    sink = int(training_instance.sink)
    index_to_country = {
        index: country for country, index in country_to_index.items()
    }

    def node(layer: int, country_index: int) -> int:
        return layer * width + country_index

    actual = frame.loc[
        (frame["year"] == year)
        & frame["i"].isin(country_to_index)
        & frame["j"].isin(country_to_index)
    ]
    relation_value = {
        (int(row.i), int(row.j)): float(row.value)
        for row in actual[["i", "j", "value"]].itertuples(index=False)
    }
    china_exports = sum(
        value
        for (origin, _), value in relation_value.items()
        if origin == CHINA
    )
    us_imports = sum(
        value
        for (_, destination), value in relation_value.items()
        if destination == USA
    )
    source_capacity = max(china_exports / scale, 1e-6)
    sink_capacity = max(us_imports / scale, 1e-6)
    holdover_capacity = max(source_capacity, sink_capacity)
    base: Dict[Edge, float] = {
        (source, node(0, country_to_index[CHINA])): source_capacity,
        (node(horizon, country_to_index[USA]), sink): sink_capacity,
    }
    for layer in range(horizon):
        for country_index in range(width):
            base[(node(layer, country_index), node(layer + 1, country_index))] = (
                holdover_capacity
            )
    for origin, destination in stable_relations:
        capacity = relation_value.get((origin, destination), 0.0) / scale
        if capacity <= 0:
            continue
        for layer in range(horizon):
            edge = (
                node(layer, country_to_index[origin]),
                node(layer + 1, country_to_index[destination]),
            )
            base[edge] = base.get(edge, 0.0) + capacity

    candidates: Dict[Edge, float] = {}
    owners = dict(training_instance.candidate_owner)
    probabilities: Dict[Edge, float] = {}
    draw: Dict[Edge, bool] = {}
    for edge, owner in owners.items():
        layer_origin, origin_index = divmod(edge[0], width)
        _, destination_index = divmod(edge[1], width)
        origin = index_to_country[origin_index]
        destination = index_to_country[destination_index]
        value = relation_value.get((origin, destination), 0.0) / scale
        candidates[edge] = max(value, 1e-12)
        active = value > 0
        probabilities[edge] = float(active)
        draw[edge] = active
        if layer_origin >= horizon:
            raise AssertionError("Candidate edge exceeds configured horizon")

    instance = SimpleNamespace(
        width=width,
        horizon=horizon,
        source=source,
        sink=sink,
        base_capacity=base,
        candidate_capacity=candidates,
        candidate_owner=owners,
        activation_probability=probabilities,
        estimated_activation_probability=probabilities,
        action_candidates=training_instance.action_candidates,
        shocked_country=-1,
    )
    return instance, draw
def scenario_draws(
    instance,
    probability: Mapping[Edge, float],
    scenarios: int,
    seed: int,
) -> List[Dict[Edge, bool]]:
    rng = random.Random(seed)
    return [
        {edge: rng.random() < probability[edge] for edge in instance.candidate_capacity}
        for _ in range(scenarios)
    ]
def pos_mean(matrix,weights):
    den=(matrix>0)@weights
    return np.divide(matrix@weights,den,out=np.zeros(len(matrix)),where=den>0)
