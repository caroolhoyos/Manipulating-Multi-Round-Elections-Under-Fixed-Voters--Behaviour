# Variant that stops when victory is achieved before the round limit

import random
import math
from statistics import median


def normalize_ranking(ranking):
    # Convert each preference level into a list
    normalized_ranking = []
    for voter_groups, preferences in ranking:
        normalized_preferences = [
            level if isinstance(level, list) else [level]
            for level in preferences
        ]
        normalized_ranking.append((voter_groups, normalized_preferences))
    return normalized_ranking


def get_candidates(ranking):
    # Preserve insertion order and avoid duplicates
    candidates = []
    seen = set()
    for _, preferences in ranking:
        for level in preferences:
            for c in level:
                if c not in seen:
                    seen.add(c)
                    candidates.append(c)
    return candidates


def get_ranking_depth(ranking):
    # Maximum number of preference levels in an individual ranking
    return max((len(preferences) for _, preferences in ranking), default=0)


def simulate_round(Pi_r, ranking, candidates):
    # Compute scores and eliminate candidates with the minimum score
    candidate_set = set(candidates)
    scores = dict.fromkeys(candidates, 0)

    for voter_groups, preferences in ranking:
        compact_position = 0
        for level in preferences:
            level_candidates = [c for c in level if c in candidate_set]
            if not level_candidates:
                continue
            points = Pi_r[compact_position]
            for c in level_candidates:
                scores[c] += voter_groups * points
            compact_position += 1

    minimum = min(scores.values())
    eliminated = [c for c, p in scores.items() if p == minimum]
    eliminated_set = set(eliminated)
    survivors = [c for c in candidates if c not in eliminated_set]
    return eliminated, survivors, scores


def get_winner(survivors, scores=None, break_tie_by_score=False):
    # Return the winning candidate
    if len(survivors) == 1:
        return survivors[0]
    if break_tie_by_score and survivors and scores:
        # Randomly break a tie between the surviving candidates with the top score
        highest_score = max(scores[candidate] for candidate in survivors)
        leaders = [
            candidate
            for candidate in survivors
            if scores[candidate] == highest_score
        ]
        return random.choice(leaders)
    return None


def clear_rounds(child, start):
    # Clear rounds that will no longer be simulated
    for remaining_round in child[start:]:
        remaining_round[:] = [0] * len(remaining_round)


def fitness(result, cand, max_rounds):
    # Fitness function
    winner, _, _, rounds_survived, _, _ = result
    if winner == cand and max_rounds > 0:
        # Reward victories achieved in fewer rounds
        return 1.0 + (max_rounds - rounds_survived) / max_rounds

    return 0.0 if max_rounds == 0 else 0.8 * rounds_survived / max_rounds


def initialize_population(n, c, k, a, b):
    # Generate an initial population of random scores in descending order
    P = []
    for i in range(n):
        P_i = []
        for r in range(k):
            p_r = [random.randint(a, b) for _ in range(c)]
            p_r = sorted(p_r, reverse=True)
            P_i.append(p_r)
        P.append(P_i)
    return P


def pair_parents(population):
    # Shuffle the population and pair parents
    parents = []
    shuffled = population.copy()
    random.shuffle(shuffled)
    for i in range(0, len(shuffled), 2):
        if i + 1 < len(shuffled):
            parents.append((shuffled[i], shuffled[i + 1]))
        else:
            parents.append((shuffled[i], shuffled[0]))
    return parents


def uniform_crossover(parents):
    # Randomly combine values from both parent vectors
    children = []
    for p1, p2 in parents:
        child1 = []
        child2 = []
        for r in range(len(p1)):
            round1 = []
            round2 = []
            for j in range(len(p1[r])):
                if random.choice([True, False]):
                    round1.append(p1[r][j])
                    round2.append(p2[r][j])
                else:
                    round1.append(p2[r][j])
                    round2.append(p1[r][j])
            round1 = sorted(round1, reverse=True)
            round2 = sorted(round2, reverse=True)
            child1.append(round1)
            child2.append(round2)
        children.append(child1)
        children.append(child2)
    return children


def mutate_round(round_values, alive_count, mutation_prob, effective_sigma, a, b):
    # Limit active positions by surviving candidates and ranking depth
    active_position_count = min(alive_count, len(round_values))
    was_mutated = False
    if mutation_prob > 0:
        for j in range(active_position_count):
            if random.random() <= mutation_prob:
                delta = random.gauss(0, effective_sigma)
                new_value = round_values[j] + delta
                round_values[j] = int(round(max(a, min(b, new_value))))
                was_mutated = True
    if was_mutated:
        round_values[:active_position_count] = sorted(round_values[:active_position_count], reverse=True)
    round_values[active_position_count:] = [0] * (
        len(round_values) - active_position_count
    )


def simulate_election(Pi, ranking, cand, k, candidates=None):
    # Simulate rounds until the candidate is eliminated or leads a round
    if candidates is None:
        candidates = get_candidates(ranking)

    survivors = candidates[:]
    rounds_survived = 0
    last_score = []
    winning_round = None

    if cand not in survivors:
        return None, survivors, False, rounds_survived, last_score, winning_round

    rounds_to_simulate = min(k, len(Pi))

    for r in range(rounds_to_simulate):
        if len(survivors) == 1:
            winner = survivors[0]
            if winner == cand and winning_round is None:
                winning_round = rounds_survived
            return winner, survivors, cand in survivors, rounds_survived, last_score, winning_round

        Pi_r = Pi[r]
        eliminated, new_survivors, scores = simulate_round(Pi_r, ranking, survivors)
        last_score = scores
        round_leader = get_winner(survivors, scores, break_tie_by_score=True)
        if cand in eliminated:
            winner = new_survivors[0] if len(new_survivors) == 1 else None
            return winner, new_survivors, False, rounds_survived, last_score, winning_round

        rounds_survived += 1
        survivors = new_survivors[:]

        if len(survivors) == 0:
            return None, survivors, False, rounds_survived, last_score, winning_round

        if round_leader == cand and winning_round is None:
            # Treat the candidate as the winner from the first round they lead
            winning_round = rounds_survived
            return cand, survivors, cand in survivors, rounds_survived, last_score, winning_round

    if len(survivors) == 1:
        winner = survivors[0]
        return winner, survivors, cand in survivors, rounds_survived, last_score, winning_round

    winner = get_winner(survivors, last_score, break_tie_by_score=True)

    return winner, survivors, cand in survivors, rounds_survived, last_score, winning_round


def simulate_mutated_election(child, candidates, cand, max_rounds, mutation_prob, effective_sigma, a, b, ranking):
    # Simulate, mutate, and stop evaluation when the candidate wins a given round
    survivors = candidates[:]
    rounds_survived = 0
    last_score = {}
    winning_round = None

    if cand not in survivors:
        clear_rounds(child, 0)
        return None, survivors, False, 0, last_score, winning_round

    if max_rounds == 0:
        winner = get_winner(survivors, break_tie_by_score=False)
        clear_rounds(child, 0)
        if winner == cand:
            winning_round = 0
        return winner, survivors, True, 0, last_score, winning_round

    rounds_to_simulate = min(max_rounds, len(child))

    for r in range(rounds_to_simulate):
        round_values = child[r]

        if len(survivors) <= 1:
            winner = get_winner(survivors)
            if winner == cand and winning_round is None:
                winning_round = rounds_survived
            clear_rounds(child, r)
            return (winner, survivors, cand in survivors, rounds_survived, last_score, winning_round,)

        mutate_round(round_values, len(survivors), mutation_prob, effective_sigma, a, b)
        eliminated, new_survivors, scores = simulate_round(round_values, ranking, survivors)
        last_score = scores
        round_leader = get_winner(survivors, scores, break_tie_by_score=True)

        if cand in eliminated:
            is_last_round = r + 1 == rounds_to_simulate

            winner = get_winner(new_survivors, scores, break_tie_by_score=is_last_round)

            clear_rounds(child, r + 1)
            return (winner, new_survivors, False, rounds_survived, last_score, winning_round,)

        rounds_survived += 1
        survivors = new_survivors

        if not survivors:
            clear_rounds(child, r + 1)
            return None, survivors, False, rounds_survived, last_score, winning_round

        if round_leader == cand and winning_round is None:
            # Store the first winning round and clear later rounds
            winning_round = rounds_survived
            clear_rounds(child, rounds_survived)
            return (cand, survivors, cand in survivors, rounds_survived, last_score, winning_round,)

        if len(survivors) == 1:
            winner = survivors[0]
            if winner == cand and winning_round is None:
                winning_round = rounds_survived
            clear_rounds(child, r + 1)
            return (winner, survivors, cand in survivors, rounds_survived, last_score, winning_round,)

    winner = get_winner(survivors, last_score, break_tie_by_score=True)

    clear_rounds(child, rounds_to_simulate)
    return (winner, survivors, cand in survivors, rounds_survived, last_score, winning_round,)


def mutate(children, mutation_prob, a, b, ranking, candidates, cand, max_rounds, sigma=None):
    # Mutate offspring and evaluate each election outcome
    effective_sigma = (b - a) * 0.5 if sigma is None else sigma
    results = [simulate_mutated_election(child, candidates, cand, max_rounds, mutation_prob, effective_sigma, a, b, ranking)
                  for child in children]

    return children, results


def rank_selection(family, fitness_values, results, pop_size):
    # Select individuals according to their ranking position
    indexed = sorted(range(len(family)), key=lambda i: fitness_values[i])
    weights = [0.0] * len(family)
    start_time = 0
    while start_time < len(indexed):
        end = start_time + 1
        value = fitness_values[indexed[start_time]]
        while end < len(indexed) and fitness_values[indexed[end]] == value:
            end += 1
        mean_rank = ((start_time + 1) + end) / 2
        for position in range(start_time, end):
            weights[indexed[position]] = mean_rank
        start_time = end

    selected_idx = random.choices(range(len(family)), weights=weights, k=pop_size)
    new_pop = [family[i] for i in selected_idx]
    new_fitness = [fitness_values[i] for i in selected_idx]
    new_results = [results[i] for i in selected_idx]
    return new_pop, new_fitness, new_results


def roulette_selection(family, fitness_values, results, pop_size):
    # Assign probability in proportion to each individual's fitness
    minimum = min(fitness_values)
    weights = [f - minimum + 1 for f in fitness_values]
    selected_idx = random.choices(range(len(family)), weights=weights, k=pop_size)
    new_pop = [family[i] for i in selected_idx]
    new_fitness = [fitness_values[i] for i in selected_idx]
    new_results = [results[i] for i in selected_idx]
    return new_pop, new_fitness, new_results


def select_population(family, fitness_values, results, pop_size, selection_method):
    # Apply the selected selection method
    if selection_method == "rank":
        return rank_selection(family, fitness_values, results, pop_size)
    if selection_method == "roulette":
        return roulette_selection(family, fitness_values, results, pop_size)
    raise ValueError("selection_method must be 'rank' or 'roulette'.")


def genetic_election(ranking, cand, generations, mutation_prob, pop_size, k=None, a=0, b=100, return_history=False, selection_method="rank"):

    # Initialize the ranking and population
    ranking = normalize_ranking(ranking)
    candidates = get_candidates(ranking)
    candidate_count = len(candidates)
    ranking_depth = get_ranking_depth(ranking)

    if k is None:
        k = candidate_count - 1
    if k < 0:
        raise ValueError("k must be greater than or equal to 0.")

    max_rounds = max(min(k, candidate_count - 1), 0)

    population, population_results = mutate(initialize_population(pop_size, ranking_depth, k, a, b), 0, a, b, ranking, candidates, cand, max_rounds,)
    population_fitness = [fitness(result, cand, max_rounds) for result in population_results]

    best_final_fitness = -math.inf
    best_candidate = population[0]
    best_result = population_results[0]
    history = []

    for gen in range(generations):
        # Crossover, mutation, and fitness evaluation for each generation
        parents = pair_parents(population)
        children = uniform_crossover(parents)

        sigma = (b - a) * 0.35 * (1 - gen / generations)
        mutated_pop, mutated_results = mutate(children, mutation_prob, a, b, ranking, candidates, cand, max_rounds, sigma=sigma,)

        children_fitness = [fitness(r, cand, max_rounds) for r in mutated_results]

        family = population + mutated_pop
        family_results = population_results + mutated_results
        fitness_values = population_fitness + children_fitness

        best_pos_generation = max(range(len(fitness_values)), key=fitness_values.__getitem__)
        best_fitness_generation = fitness_values[best_pos_generation]

        updated_elite = best_fitness_generation > best_final_fitness
        if updated_elite:
            best_final_fitness = best_fitness_generation
            best_candidate = family[best_pos_generation]
            best_result = family_results[best_pos_generation]

        if return_history:
            history.append({"generation": gen + 1, "best_fitness": best_final_fitness, "generation_best_fitness": best_fitness_generation, "average_fitness": sum(fitness_values) / len(fitness_values), "median_fitness": median(fitness_values), })

        # Keep the best individual and select the rest of the new population
        if updated_elite:
            family_for_selection = family[:best_pos_generation] + family[best_pos_generation + 1:]
            fitness_for_selection = fitness_values[:best_pos_generation] + fitness_values[best_pos_generation + 1:]
            results_for_selection = family_results[:best_pos_generation] + family_results[best_pos_generation + 1:]
        else:
            family_for_selection = family
            fitness_for_selection = fitness_values
            results_for_selection = family_results

        selected_pop, selected_fitness, selected_results = select_population(family_for_selection, fitness_for_selection, results_for_selection, pop_size - 1, selection_method,)
        population = [best_candidate] + selected_pop
        population_fitness = [best_final_fitness] + selected_fitness
        population_results = [best_result] + selected_results

    result = best_result

    if return_history:
        return best_candidate, best_final_fitness, result, history
    return best_candidate, best_final_fitness, result
