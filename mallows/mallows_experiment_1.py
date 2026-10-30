from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
from random import Random
import random
from statistics import median
import time
import sys
from types import SimpleNamespace



SRC_DIR = Path(__file__).resolve().parent
MODULES_DIR = SRC_DIR.parent
if str(MODULES_DIR) not in sys.path:
    sys.path.insert(0, str(MODULES_DIR))

IMPARTIAL_CULTURE_DIR = MODULES_DIR / "impartial_culture"
if str(IMPARTIAL_CULTURE_DIR) not in sys.path:
    sys.path.insert(0, str(IMPARTIAL_CULTURE_DIR))

from genetic_algorithms.genetic_algorithm import genetic_election
from genetic_algorithms.genetic_algorithm_plots import create_convergence_plots
from impartial_culture_heatmap import create_latex_heatmap

# General configuration

CANDIDATES = list("ABCDE")
VOTERS_PER_INSTANCE = 10000
INSTANCES_PER_CASE = 30
RUNS_PER_TARGET = 5
SEED_BASE = 20260729

GENETIC_CONFIGURATION = {
    "name": "exploratory",
    "generations": 150,
    "mutation_prob": 0.10,
    "pop_size": 50,
    "k": None,  # default: number of candidates - 1
}

FIXED_PARAMETERS = {
    "a": 0,
    "b": 5,
}

OUTPUT_DIR = (
    Path(__file__).resolve().parent
    / "results"
    / "mallows_experiment_1"
)

# Evaluate all candidates to compare their results in each instance
BASE_TARGETS = [
    (f"pole{index}", candidate)
    for index, candidate in enumerate(CANDIDATES, start=1)
]


# Single-center cases


ONE_CENTER_CASES = [
    {
        "name": "one_very_concentrated_center",
        "description": "A single center with highly concentrated preferences.",
        "blocks": [
            {"center": "ABCDE", "phi": 0.10, "proportion": 1.0},
        ],
        "targets": BASE_TARGETS,
    },
    {
        "name": "one_medium_concentration_center",
        "description": "A single center with intermediate dispersion.",
        "blocks": [
            {"center": "ABCDE", "phi": 0.50, "proportion": 1.0},
        ],
        "targets": BASE_TARGETS,
    },
    {
        "name": "one_very_dispersed_center",
        "description": "A single center with fairly dispersed rankings.",
        "blocks": [
            {"center": "ABCDE", "phi": 0.85, "proportion": 1.0},
        ],
        "targets": BASE_TARGETS,
    },

]


# Two-center cases

TWO_CENTER_CASES = [
    {
        "name": "two_balanced_poles",
        "description": (
            "Two equally sized, highly cohesive blocks with opposite "
            "centers."
        ),
        "blocks": [
            {"center": "ABCDE", "phi": 0.15, "proportion": 0.50},
            {"center": "EDCBA", "phi": 0.15, "proportion": 0.50},
        ],
        "targets": BASE_TARGETS,
    },
    {
        "name": "two_poles_60_40_majority",
        "description": (
            "The centers are opposite, but the first block has a majority."
        ),
        "blocks": [
            {"center": "ABCDE", "phi": 0.15, "proportion": 0.65},
            {"center": "EDCBA", "phi": 0.15, "proportion": 0.35},
        ],
        "targets": BASE_TARGETS,
    },
    {
        "name": "small_but_cohesive_minority",
        "description": (
            "A dispersed majority competes with a highly cohesive minority "
            "around the opposite center."
        ),
        "blocks": [
            {"center": "ABCDE", "phi": 0.85, "proportion": 0.70},
            {"center": "EDCBA", "phi": 0.10, "proportion": 0.30},
        ],
        "targets": BASE_TARGETS,
    },
]


# Mallows generation with Kendall distance


def validate_center(center, candidates):
    # Check that the center contains all candidates
    if isinstance(center, str):
        center = list(center)
    else:
        center = list(center)

    if len(center) != len(candidates) or set(center) != set(candidates):
        raise ValueError(f"The center {center} is not a permutation of {candidates}.")

    return center


def sample_mallows_kendall(center, phi, rng):
    # Generate a ranking with the Mallows-Kendall model
    if not 0.0 <= phi <= 1.0:
        raise ValueError("phi must be in the interval [0,1].")

    ranking = []

    for i, candidate in enumerate(center):
        if phi == 0.0:
            position = i
        else:
            positions = list(range(i + 1))
            weights_list = [phi ** (i - j) for j in positions]
            position = rng.choices(positions, weights=weights_list, k=1)[0]

        ranking.insert(position, candidate)

    return tuple(ranking)


def allocate_voters(num_voters, proportions):
    # Allocate voters among blocks without losing any to rounding
    if num_voters <= 0:
        raise ValueError("The number of voters must be positive.")
    if not proportions:
        raise ValueError("At least one voter block is required.")
    if any(p < 0 for p in proportions):
        raise ValueError("Proportions cannot be negative.")

    total_sum = sum(proportions)
    if total_sum <= 0:
        raise ValueError("The sum of proportions must be positive.")

    normalized = [p / total_sum for p in proportions]
    exact_amounts = [num_voters * p for p in normalized]
    amounts = [math.floor(x) for x in exact_amounts]

    remaining = num_voters - sum(amounts)
    remainder_order = sorted(range(len(amounts)), key=lambda i: exact_amounts[i] - amounts[i], reverse=True,)

    for i in remainder_order[:remaining]:
        amounts[i] += 1

    return amounts


def generate_mixed_mallows_ranking(candidates, blocks, num_voters, seed):
    # Generate and group rankings from one or more Mallows blocks
    rng = Random(seed)

    centers = [
        validate_center(block["center"], candidates)
        for block in blocks
    ]
    proportions = [block["proportion"] for block in blocks]
    amounts = allocate_voters(num_voters, proportions)

    counts = Counter()

    for block_idx, (block, center, amount) in enumerate(zip(blocks, centers, amounts)):
        phi = float(block["phi"])

        # Use an independent reproducible seed for each block
        block_seed = rng.randrange(0, 2**63) + block_idx
        block_rng = Random(block_seed)

        for _ in range(amount):
            order = sample_mallows_kendall(center=center, phi=phi, rng=block_rng,)
            counts[order] += 1

    ranking = [
        (votes, [[candidate] for candidate in order])
        for order, votes in counts.most_common()
    ]

    block_metadata = []
    for block, amount in zip(blocks, amounts):
        block_metadata.append({"center": "".join(block["center"]), "phi": float(block["phi"]), "proportion": float(block["proportion"]), "voters": amount,})

    return ranking, block_metadata


# Descriptive statistics


def position_matrix(ranking, candidates):
    # Count each candidate's votes at every position
    matrix = {
        candidate: [0 for _ in range(len(candidates))]
        for candidate in candidates
    }

    for votes, preferences in ranking:
        for position, level in enumerate(preferences):
            for candidate in level:
                matrix[candidate][position] += votes

    return matrix


def calculate_position_statistics(matrix, candidates, num_voters):
    # Calculate position statistics for each candidate
    statistics = {}

    for candidate in candidates:
        frequencies = matrix[candidate]
        total = sum(frequencies)

        if total != num_voters:
            raise ValueError(f"The candidate {candidate} appears {total} times, " f"but should appear {num_voters} times.")

        mean_position = sum((position + 1) * frequency for position, frequency in enumerate(frequencies)) / num_voters

        position_variance = sum(((position + 1) - mean_position) ** 2 * frequency for position, frequency in enumerate(frequencies)) / num_voters

        statistics[candidate] = {
            "mean_position": mean_position,
            "position_deviation": math.sqrt(position_variance),
            "first_place_frequency": frequencies[0] / num_voters,
            "last_place_frequency": frequencies[-1] / num_voters,
        }

    ordered = sorted(candidates, key=lambda c: (statistics[c]["mean_position"], candidates.index(c),),)

    for rank_value, candidate in enumerate(ordered, start=1):
        statistics[candidate]["mean_position_rank"] = rank_value

    return statistics


def positions_in_centers(candidate, blocks):
    # Get the candidate's position in each center
    positions = []

    for block in blocks:
        center = list(block["center"])
        positions.append(center.index(candidate) + 1)

    return positions


def generate_heatmap(matrix, candidates, statistics, experimental_block, case_name, instance_id, output_dir):
    # Generate an instance heatmap
    folder = (
        output_dir
        / experimental_block
        / case_name
        / f"instance_{instance_id:02d}"
    )
    folder.mkdir(parents=True, exist_ok=True)

    base = folder / f"instance_heatmap_{instance_id:02d}"
    mean_positions = {
        candidate: statistics[candidate]["mean_position"]
        for candidate in candidates
    }

    return create_latex_heatmap(matrix=matrix, candidates=candidates, output_base=base, mean_positions=mean_positions, compile_pdf=False,)


# GA execution


def genetic_parameters(configuration):
    # Combine the genetic configuration with fixed parameters
    parameters = FIXED_PARAMETERS.copy()
    parameters.update({"generations": configuration["generations"], "mutation_prob": configuration["mutation_prob"], "pop_size": configuration["pop_size"], "k": configuration["k"],})
    return parameters


def run_once(ranking, target_candidate, parameters, run_seed, output_dir):
    # Run the genetic algorithm once and save its plots
    random.seed(run_seed)
    start_time = time.perf_counter()

    best_candidate, best_fitness, result, history = genetic_election(ranking=ranking, cand=target_candidate, return_history=True, **parameters,)

    elapsed_time = time.perf_counter() - start_time
    winner, survivors, candidate_alive, rounds_survived, last_score = result

    output_dir.mkdir(parents=True, exist_ok=True)
    create_convergence_plots(history, output_dir)

    return {"score": best_candidate, "best_fitness": best_fitness, "elapsed_time": elapsed_time, "winner": winner, "candidate_alive": candidate_alive, "rounds_survived": rounds_survived, "survivors": survivors, "last_score": last_score, "success": winner == target_candidate,}


def serialize(value):
    # Convert a value to compact JSON
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"),)


def run_target(ranking, experimental_block, case, instance_id, total_case_instances, num_voters, configuration, target_category, target_candidate, target_idx, runs, instance_seed, statistics, block_metadata, output_dir):
    # Run and summarize tests for a target candidate
    parameters = genetic_parameters(configuration)
    results = []
    candidate_data = statistics[target_candidate]
    central_positions = positions_in_centers(target_candidate, case["blocks"],)

    print()
    print("-" * 88, flush=True)
    print(f"{experimental_block} | case={case['name']} | " f"instance={instance_id}/{total_case_instances} | " f"target={target_candidate} ({target_category})", flush=True,)
    print(f"mean position={candidate_data['mean_position']:.3f} | " f"position dev.={candidate_data['position_deviation']:.3f} | " f"first-place freq.={candidate_data['first_place_frequency']:.3f}", flush=True,)

    for run_idx in range(runs):
        run_seed = (
            instance_seed * 100_000
            + target_idx * 1_000
            + run_idx
        )

        plots_dir = (
            output_dir
            / "plots"
            / f"{target_category}_{target_candidate}"
            / f"run_{run_idx + 1:02d}"
        )
        result = run_once(ranking=ranking, target_candidate=target_candidate, parameters=parameters, run_seed=run_seed, output_dir=plots_dir,)
        results.append(result)

        print(f"  Run {run_idx + 1:02d}/{runs}: " f"winner={result['winner']} | " f"success={'yes' if result['success'] else 'no'} | " f"rounds={result['rounds_survived']} | " f"fitness={result['best_fitness']:.3f} | " f"time={result['elapsed_time']:.2f}s", flush=True,)

    successes = sum(result["success"] for result in results)
    best_result = max(results, key=lambda result: result["best_fitness"],)

    common_fields = {
        "experimental_block": experimental_block,
        "case": case["name"],
        "case_description": case["description"],
        "instance": instance_id,
        "C": len(CANDIDATES),
        "v": num_voters,
        "distinct_rankings": len(ranking),
        "mallows_blocks": serialize(block_metadata),
        "configuration": configuration["name"],
        "generations": configuration["generations"],
        "pop_size": configuration["pop_size"],
        "mutation_prob": configuration["mutation_prob"],
        "c_star": target_candidate,
        "target_category": target_category,
        "positions_in_centers": serialize(central_positions),
        "mean_position_rank": candidate_data["mean_position_rank"],
        "mean_position": candidate_data["mean_position"],
        "position_deviation": candidate_data["position_deviation"],
        "first_place_frequency": candidate_data["first_place_frequency"],
        "last_place_frequency": candidate_data["last_place_frequency"],
    }

    summary = {
        **common_fields,
        "runs": runs,
        "successes": successes,
        "success_percentage": 100.0 * successes / runs,
        # Save indicators for comparing instances
        "any_solution_found": successes > 0,
        "all_runs_successful": successes == runs,
        "median_fitness": median(result["best_fitness"] for result in results),
        "median_rounds_survived": median(result["rounds_survived"] for result in results),
        "median_time": median(result["elapsed_time"] for result in results),
        "best_fitness": best_result["best_fitness"],
        "best_score": serialize(best_result["score"]),
    }

    details = []
    for run_idx, result in enumerate(results, start=1):
        details.append({**common_fields, "run": run_idx, "success": result["success"], "winner": result["winner"], "candidate_alive": result["candidate_alive"], "rounds_survived": result["rounds_survived"], "best_fitness": result["best_fitness"], "score": serialize(result["score"]), "elapsed_time": result["elapsed_time"],})

    print("Summary: " f"success={summary['success_percentage']:.1f}% | " f"mediana fitness={summary['median_fitness']:.3f} | " f"mediana rounds={summary['median_rounds_survived']:.1f}", flush=True,)

    return summary, details


# Result output


def save_csv(records, output_path, fields):
    # Save a collection of records to CSV
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def create_overall_summary(details):
    # Group runs by case and target candidate
    groups = defaultdict(list)

    for record in details:
        key = (
            record["experimental_block"],
            record["case"],
            record["c_star"],
            record["target_category"],
        )
        groups[key].append(record)

    summary = []

    for key, group in groups.items():
        experimental_block, case, c_star, category = key
        successes = sum(bool(record["success"]) for record in group)

        summary.append({"experimental_block": experimental_block, "case": case, "c_star": c_star, "target_category": category, "runs": len(group), "successes": successes, "success_percentage": 100.0 * successes / len(group), "median_mean_position": median(record["mean_position"] for record in group), "median_position_deviation": median(record["position_deviation"] for record in group), "median_first_place_frequency": median(record["first_place_frequency"] for record in group), "median_fitness": median(record["best_fitness"] for record in group), "median_rounds_survived": median(record["rounds_survived"] for record in group), "median_time": median(record["elapsed_time"] for record in group),})

    return sorted(summary, key=lambda r: (r["experimental_block"], r["case"], CANDIDATES.index(r["c_star"]),),)


def create_across_instances_summary(summaries):
    # Summarize results using each instance as the experimental unit
    groups = defaultdict(list)

    for record in summaries:
        key = (
            record["experimental_block"],
            record["case"],
            record["c_star"],
            record["target_category"],
        )
        groups[key].append(record)

    summary = []

    for key, group in groups.items():
        experimental_block, case, c_star, category = key

        percentages_by_instance = [
            record["success_percentage"] for record in group
        ]
        total_runs = sum(record["runs"] for record in group)
        total_successes = sum(record["successes"] for record in group)

        instances_with_any_success = sum(record["successes"] > 0 for record in group)
        instances_with_full_success = sum(record["successes"] == record["runs"] for record in group)

        num_instances = len(group)

        summary.append({"experimental_block": experimental_block, "case": case, "c_star": c_star, "target_category": category, "num_instances": num_instances, "instances_with_any_success": (instances_with_any_success), "percentage_instances_with_any_success": (100.0 * instances_with_any_success / num_instances), "instances_with_full_success": instances_with_full_success, "percentage_instances_with_full_success": (100.0 * instances_with_full_success / num_instances), "total_runs": total_runs, "total_successes": total_successes, "overall_success_percentage": (100.0 * total_successes / total_runs if total_runs > 0 else 0.0), "mean_success_per_instance": (sum(percentages_by_instance) / num_instances), "median_success_per_instance": median(percentages_by_instance), "minimum_success_per_instance": min(percentages_by_instance), "maximum_success_per_instance": max(percentages_by_instance), "median_mean_position_across_instances": median(record["mean_position"] for record in group), "median_position_deviation_across_instances": median(record["position_deviation"] for record in group), "median_first_place_frequency_across_instances": median(record["first_place_frequency"] for record in group), "median_fitness_across_instances": median(record["median_fitness"] for record in group), "median_rounds_across_instances": median(record["median_rounds_survived"] for record in group), "median_time_across_instances": median(record["median_time"] for record in group),})

    return sorted(summary, key=lambda r: (r["experimental_block"], r["case"], CANDIDATES.index(r["c_star"]),),)


def escape_latex(text_value):
    # Escape LaTeX special characters
    replacements = {
        "\\": r"\textbackslash{}",
        "_": r"\_",
        "%": r"\%",
        "&": r"\&",
        "#": r"\#",
        "$": r"\$",
        "{": r"\{",
        "}": r"\}",
    }
    return "".join(replacements.get(c, c) for c in str(text_value))


def create_latex_table(overall_summary):
    # Generate the overall-summary LaTeX table
    rows = []

    for record in overall_summary:
        rows.append(f"{escape_latex(record['case'])} & " f"${record['c_star']}$ & " f"{record['median_mean_position']:.2f} & " f"{record['median_position_deviation']:.2f} & " f"{100 * record['median_first_place_frequency']:.1f} & " f"{record['runs']} & " f"{record['success_percentage']:.1f} & " f"{record['median_fitness']:.2f} & " f"{record['median_rounds_survived']:.1f} \\\\")

    body = "\n".join(rows)

    return rf"""\begin{{longtable}}{{@{{}}l c c c c c c c c@{{}}}}
\caption{{Aggregate genetic algorithm results for the Mallows cases.}}
\label{{tab:results_mallows}} \\
\toprule
\textbf{{Case}}
& \textbf{{$c^\star$}}
& \textbf{{Mean pos.}}
& \textbf{{Pos. dev.}}
& \textbf{{First (\%)}}
& \textbf{{Runs}}
& \textbf{{Success (\%)}}
& \textbf{{Fitness}}
& \textbf{{Rounds}} \\
\midrule
\endfirsthead

\toprule
\textbf{{Case}}
& \textbf{{$c^\star$}}
& \textbf{{Mean pos.}}
& \textbf{{Pos. dev.}}
& \textbf{{First (\%)}}
& \textbf{{Runs}}
& \textbf{{Success (\%)}}
& \textbf{{Fitness}}
& \textbf{{Rounds}} \\
\midrule
\endhead

{body}
\bottomrule
\end{{longtable}}
"""


def create_latex_instance_table(instance_summary):
    # Generate the per-instance-summary LaTeX table
    rows = []

    for record in instance_summary:
        rows.append(f"{escape_latex(record['case'])} & " f"${record['c_star']}$ & " f"{record['num_instances']} & " f"{record['instances_with_any_success']} & " f"{record['percentage_instances_with_any_success']:.1f} & " f"{record['median_success_per_instance']:.1f} & " f"{record['minimum_success_per_instance']:.1f} & " f"{record['maximum_success_per_instance']:.1f} & " f"{record['overall_success_percentage']:.1f} \\\\")

    body = "\n".join(rows)

    return rf"""\begin{{longtable}}{{@{{}}l c c c c c c c c@{{}}}}
\caption{{Genetic algorithm results aggregated using the instance as the experimental unit.}}
\label{{tab:results_mallows_instancias}} \\
\toprule
\textbf{{Case}}
& \textbf{{$c^\star$}}
& \textbf{{Inst.}}
& \textbf{{Successful inst.}}
& \textbf{{Successful inst. (\%)}}
& \textbf{{Median success/inst.}}
& \textbf{{Min.}}
& \textbf{{Max.}}
& \textbf{{Success ejec. (\%)}} \\
\midrule
\endfirsthead

\toprule
\textbf{{Case}}
& \textbf{{$c^\star$}}
& \textbf{{Inst.}}
& \textbf{{Successful inst.}}
& \textbf{{Successful inst. (\%)}}
& \textbf{{Median success/inst.}}
& \textbf{{Min.}}
& \textbf{{Max.}}
& \textbf{{Success ejec. (\%)}} \\
\midrule
\endhead

{body}
\bottomrule
\end{{longtable}}
"""


def save_results(summaries, details, positions, output_dir):
    # Save results and summaries in several formats
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_path = output_dir / "results_by_instance.csv"
    details_path = output_dir / "run_results.csv"
    positions_path = output_dir / "candidate_statistics.csv"
    global_path = output_dir / "overall_summary.csv"
    instances_path = output_dir / "across_instances_summary.csv"
    table_path = output_dir / "results_table.tex"
    instance_table_path = output_dir / "instance_results_table.tex"

    summary_fields = [
        "experimental_block",
        "case",
        "case_description",
        "instance",
        "C",
        "v",
        "distinct_rankings",
        "mallows_blocks",
        "configuration",
        "generations",
        "pop_size",
        "mutation_prob",
        "c_star",
        "target_category",
        "positions_in_centers",
        "mean_position_rank",
        "mean_position",
        "position_deviation",
        "first_place_frequency",
        "last_place_frequency",
        "runs",
        "successes",
        "success_percentage",
        "any_solution_found",
        "all_runs_successful",
        "median_fitness",
        "median_rounds_survived",
        "median_time",
        "best_fitness",
        "best_score",
    ]

    detail_fields = [
        "experimental_block",
        "case",
        "case_description",
        "instance",
        "C",
        "v",
        "distinct_rankings",
        "mallows_blocks",
        "configuration",
        "generations",
        "pop_size",
        "mutation_prob",
        "c_star",
        "target_category",
        "positions_in_centers",
        "mean_position_rank",
        "mean_position",
        "position_deviation",
        "first_place_frequency",
        "last_place_frequency",
        "run",
        "success",
        "winner",
        "candidate_alive",
        "rounds_survived",
        "best_fitness",
        "score",
        "elapsed_time",
    ]

    position_fields = [
        "experimental_block",
        "case",
        "case_description",
        "instance",
        "instance_seed",
        "mallows_blocks",
        "candidate",
        "positions_in_centers",
        "mean_position",
        "position_deviation",
        "first_place_frequency",
        "last_place_frequency",
        "mean_position_rank",
        "target_category",
    ]

    overall_summary = create_overall_summary(details)
    instance_summary = create_across_instances_summary(summaries)

    overall_fields = [
        "experimental_block",
        "case",
        "c_star",
        "target_category",
        "runs",
        "successes",
        "success_percentage",
        "median_mean_position",
        "median_position_deviation",
        "median_first_place_frequency",
        "median_fitness",
        "median_rounds_survived",
        "median_time",
    ]

    instance_fields = [
        "experimental_block",
        "case",
        "c_star",
        "target_category",
        "num_instances",
        "instances_with_any_success",
        "percentage_instances_with_any_success",
        "instances_with_full_success",
        "percentage_instances_with_full_success",
        "total_runs",
        "total_successes",
        "overall_success_percentage",
        "mean_success_per_instance",
        "median_success_per_instance",
        "minimum_success_per_instance",
        "maximum_success_per_instance",
        "median_mean_position_across_instances",
        "median_position_deviation_across_instances",
        "median_first_place_frequency_across_instances",
        "median_fitness_across_instances",
        "median_rounds_across_instances",
        "median_time_across_instances",
    ]

    save_csv(summaries, summary_path, summary_fields)
    save_csv(details, details_path, detail_fields)
    save_csv(positions, positions_path, position_fields)
    save_csv(overall_summary, global_path, overall_fields)
    save_csv(instance_summary, instances_path, instance_fields)

    table_path.write_text(create_latex_table(overall_summary), encoding="utf-8",)
    instance_table_path.write_text(create_latex_instance_table(instance_summary), encoding="utf-8",)

    return (summary_path, details_path, positions_path, global_path, instances_path, table_path, instance_table_path,)


# CLI and main program


def select_cases(block, case_names):
    # Select the cases requested by the user
    cases = []

    if block in {"one-center", "all"}:
        cases.extend(("one_center", case) for case in ONE_CENTER_CASES)

    if block in {"two-centers", "all"}:
        cases.extend(("two_centers", case) for case in TWO_CENTER_CASES)

    if case_names:
        names = set(case_names)
        cases = [
            (experiment_block, case)
            for experiment_block, case in cases
            if case["name"] in names
        ]

        missing = names - {case["name"] for _, case in cases}
        if missing:
            raise ValueError("Cases not found in the selected block: " + ", ".join(sorted(missing)))

    return cases


def validate_arguments(args):
    # Check that arguments are valid
    if args.voters <= 0:
        raise ValueError("The number of voters must be positive.")
    if args.instances <= 0:
        raise ValueError("The number of instances must be positive.")
    if args.runs <= 0:
        raise ValueError("The number of runs must be positive.")
    if args.generations <= 0:
        raise ValueError("The number of generations must be positive.")
    if args.pop_size <= 0:
        raise ValueError("The population size must be positive.")
    if not 0.0 <= args.mutation_prob <= 1.0:
        raise ValueError("The mutation probability must be in [0,1].")
    if args.k is not None and args.k < 0:
        raise ValueError("k must be greater than or equal to 0.")


def main():
    # Run the complete Mallows experiment
    args = SimpleNamespace(
        block="all",
        cases=None,
        voters=VOTERS_PER_INSTANCE,
        instances=INSTANCES_PER_CASE,
        runs=RUNS_PER_TARGET,
        generations=GENETIC_CONFIGURATION["generations"],
        pop_size=GENETIC_CONFIGURATION["pop_size"],
        mutation_prob=GENETIC_CONFIGURATION["mutation_prob"],
        k=GENETIC_CONFIGURATION["k"],
    )
    validate_arguments(args)

    configuration = {
        "name": "fixed",
        "generations": args.generations,
        "mutation_prob": args.mutation_prob,
        "pop_size": args.pop_size,
        "k": args.k,
    }

    cases = select_cases(args.block, args.cases)
    if not cases:
        raise ValueError("No experimental case was selected.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    summaries = []
    details = []
    positions = []

    total_targets = sum(len(case["targets"]) for _, case in cases)
    total_runs = (
        args.instances * total_targets * args.runs
    )

    print("Starting the Mallows experiment", flush=True)
    print(f"Output: {OUTPUT_DIR}", flush=True)
    print(f"Candidates: {CANDIDATES}", flush=True)
    print(f"Voters per instance: {args.voters}", flush=True)
    print(f"Instances per case: {args.instances}", flush=True)
    print(f"Runs per target: {args.runs}", flush=True)
    print(f"GA configuration: {configuration}", flush=True)
    print(f"Selected cases: {len(cases)}", flush=True)
    print(f"Total genetic algorithm runs: {total_runs}", flush=True)

    for case_idx, (experimental_block, case) in enumerate(cases):
        print()
        print("=" * 88, flush=True)
        print(f"CASE {case_idx + 1}/{len(cases)}: {case['name']}", flush=True,)
        print(case["description"], flush=True)
        print(f"Blocks: {case['blocks']}", flush=True)

        for instance_idx in range(args.instances):
            instance_id = instance_idx + 1
            instance_dir = (
                OUTPUT_DIR
                / experimental_block
                / case["name"]
                / f"instance_{instance_id:02d}"
            )
            instance_seed = (
                SEED_BASE
                + case_idx * 10_000
                + instance_idx
            )

            ranking, block_metadata = generate_mixed_mallows_ranking(candidates=CANDIDATES, blocks=case["blocks"], num_voters=args.voters, seed=instance_seed,)

            matrix = position_matrix(ranking, CANDIDATES)
            statistics = calculate_position_statistics(matrix=matrix, candidates=CANDIDATES, num_voters=args.voters,)

            category_by_candidate = {
                candidate: category
                for category, candidate in case["targets"]
            }

            for candidate in CANDIDATES:
                data = statistics[candidate]
                positions.append({"experimental_block": experimental_block, "case": case["name"], "case_description": case["description"], "instance": instance_id, "instance_seed": instance_seed, "mallows_blocks": serialize(block_metadata), "candidate": candidate, "positions_in_centers": serialize(positions_in_centers(candidate, case["blocks"],)), "mean_position": data["mean_position"], "position_deviation": data["position_deviation"], "first_place_frequency": data["first_place_frequency"], "last_place_frequency": data["last_place_frequency"], "mean_position_rank": data["mean_position_rank"], "target_category": category_by_candidate.get(candidate, "",),})

            print()
            print(f"Instance {instance_id}/{args.instances} | " f"seed={instance_seed} | " f"distinct rankings={len(ranking)}", flush=True,)

            for candidate in CANDIDATES:
                data = statistics[candidate]
                print(f"  {candidate}: mean={data['mean_position']:.3f}, " f"dev.={data['position_deviation']:.3f}, " f"first={100 * data['first_place_frequency']:.1f}%", flush=True,)

            _pdf_path, svg_path, tex_path = generate_heatmap(matrix=matrix, candidates=CANDIDATES, statistics=statistics, experimental_block=experimental_block, case_name=case["name"], instance_id=instance_id, output_dir=OUTPUT_DIR,)

            print(f"SVG heatmap: {svg_path}", flush=True)
            print(f"TikZ heatmap: {tex_path}", flush=True)

            for target_idx, (category, candidate) in enumerate(case["targets"]):
                summary, target_details = run_target(ranking=ranking, experimental_block=experimental_block, case=case, instance_id=instance_id, total_case_instances=args.instances, num_voters=args.voters, configuration=configuration, target_category=category, target_candidate=candidate, target_idx=target_idx, runs=args.runs, instance_seed=instance_seed, statistics=statistics, block_metadata=block_metadata, output_dir=instance_dir,)

                summaries.append(summary)
                details.extend(target_details)

                # Save partial results
                save_results(summaries=summaries, details=details, positions=positions, output_dir=OUTPUT_DIR,)

    paths = save_results(summaries=summaries, details=details, positions=positions, output_dir=OUTPUT_DIR,)

    print()
    print("=" * 88, flush=True)
    print("Experiment finished.", flush=True)
    print(f"Results by instance: {paths[0]}", flush=True)
    print(f"Detailed runs: {paths[1]}", flush=True)
    print(f"Candidate statistics: {paths[2]}", flush=True)
    print(f"Overall summary by runs: {paths[3]}", flush=True)
    print(f"Across-instances summary: {paths[4]}", flush=True)
    print(f"Overall LaTeX table: {paths[5]}", flush=True)
    print(f"Per-instance LaTeX table: {paths[6]}", flush=True)


if __name__ == "__main__":
    main()
