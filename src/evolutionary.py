import random

import numpy as np
import pandas as pd

from deap import base, creator, tools

from generate_dataset import FEATURES
from policies import scores_to_actions

from evaluation import (
    calculate_confusion_matrix,
    operational_loss,
    evaluate_policy,
    run_random_search
)


N_FEATURES = len(FEATURES)
N_THRESHOLDS = 3

POPULATION_SIZE = 40
GENERATIONS = 50

CROSSOVER_PROB = 0.8
MUTATION_PROB = 0.2
GENE_MUTATION_PROB = 0.3

MUTATION_SIGMA = 0.1

TOURNAMENT_SIZE = 3
ELITE_SIZE = 2

LAMBDA_FN = 50
LAMBDA_FP = 5


def generate_chromosome(rng):
    # Dirichlet distribution
    weights = rng.dirichlet(
        np.ones(N_FEATURES)
    )

    # For the thresholds, we will generate 
    # three uniform random values and sort them
    thresholds = np.sort(
        rng.uniform(
            0,
            1,
            N_THRESHOLDS
        )
    )

    chromosome = np.concatenate([
        weights,
        thresholds
    ])

    # an array of 9 numbers las 3 are thresholds
    return chromosome.tolist()


# transforms invalid chromosomes in to valid policies
def repair_chromosome(individual):

    weights = np.asarray(
        individual[:N_FEATURES],
        dtype=float
    )

    thresholds = np.asarray(
        individual[N_FEATURES:],
        dtype=float
    )

    # Remove negative weights
    weights = np.clip(
        weights,
        0,
        1
    )

    # Normalize weights
    weight_sum = weights.sum()

    if weight_sum == 0:

        weights = np.full(
            N_FEATURES,
            1 / N_FEATURES
        )

    else:

        weights = weights / weight_sum

    # Repair thresholds
    thresholds = np.clip(
        thresholds,
        0,
        1
    )

    thresholds = np.sort(thresholds)

    # Update individual in place
    individual[:] = np.concatenate([
        weights,
        thresholds
    ]).tolist()

    return individual


# outputs weights and thresholds of a chromosome
def decode_chromosome(individual):

    weights = np.asarray(
        individual[:N_FEATURES],
        dtype=float
    )

    thresholds = np.asarray(
        individual[N_FEATURES:],
        dtype=float
    )

    return weights, thresholds


# evolutionary policy
def evolutionary_policy(X, individual):

    weights, thresholds = decode_chromosome(
        individual
    )

    # matrix vector multiplication
    # produces one risk score for each alert
    scores = X @ weights

    actions = scores_to_actions(
        scores,
        thresholds
    )

    return actions


"""
Next we need to evaluate fitness

L(pi) = (C_investigation + lambda_FN*FN + lambda_FP*FP)/N
where lambda_FN = 50
        lambda_FP=5
"""

# DEAP supports minimization directly, so we do 
# not need to negate the operational loss.
def fitness_function(
    individual,
    env,
    lambda_fn=50,
    lambda_fp=5
):

    actions = evolutionary_policy(
        env.X,
        individual
    )

    results = env.execute(actions)

    predictions = results["predictions"]

    total_cost = results["costs"].sum()

    tp, tn, fp, fn = calculate_confusion_matrix(
        env.y,
        predictions
    )

    loss = operational_loss(
        total_cost=total_cost,
        fn=fn,
        fp=fp,
        n_alerts=env.n_alerts,
        lambda_fn=lambda_fn,
        lambda_fp=lambda_fp
    )

    # DEAP supports multi-objective optimization. 
    # Consequently, it expects fitness values to 
    # be returned as tuples, even when there is 
    # only one objective.
    return (float(loss),)


if not hasattr(creator, "FitnessMin"):

    creator.create(
        "FitnessMin",
        base.Fitness,
        weights=(-1.0,)
    )


if not hasattr(creator, "Individual"):

    creator.create(
        "Individual",
        list,
        fitness=creator.FitnessMin
    )





"""
Implement blend crossover
This allows offspring to explore new parameter 
combinations rather than simply copying existing 
genes
"""
def crossover(individual1, individual2):

    tools.cxBlend(
        individual1,
        individual2,
        alpha=0.5
    )

    repair_chromosome(individual1)
    repair_chromosome(individual2)

    return individual1, individual2


# Gaussian mutation
def mutate(individual):

    tools.mutGaussian(
        individual,
        mu=0,
        sigma=MUTATION_SIGMA,
        indpb=GENE_MUTATION_PROB
    )

    repair_chromosome(individual)

    return (individual,)


# The DEAP toolbox acts as a registry for the 
# components of the evolutionary algorithm.
def create_toolbox(
    env,
    seed=42,
    lambda_fn=50,
    lambda_fp=5
):

    rng = np.random.default_rng(seed)

    toolbox = base.Toolbox()

    toolbox.register(
        "chromosome",
        generate_chromosome,
        rng
    )

    toolbox.register(
        "individual",
        tools.initIterate,
        creator.Individual,
        toolbox.chromosome
    )

    toolbox.register(
        "population",
        tools.initRepeat,
        list,
        toolbox.individual
    )

    toolbox.register(
        "evaluate",
        fitness_function,
        env=env,
        lambda_fn=lambda_fn,
        lambda_fp=lambda_fp
    )


    """
    tournament selection
    is meant to randomly select a small group
    of individual and choose the best individual from that
    group
    """
    toolbox.register(
        "select",
        tools.selTournament,
        tournsize=TOURNAMENT_SIZE
    )

    # cross over
    toolbox.register(
        "mate",
        crossover
    )

    toolbox.register(
        "mutate",
        mutate
    )

    return toolbox



# initialize and evaluate the population
# These statistics will allow us to investigate 
# whether the algorithm converges and whether the 
# population becomes more homogeneous over time.
def evaluate_population(population, toolbox):

    invalid_individuals = [
        individual
        for individual in population
        if not individual.fitness.valid
    ]

    for individual in invalid_individuals:

        individual.fitness.values = (
            toolbox.evaluate(individual)
        )

    return len(invalid_individuals)


# Record population statistics
def population_statistics(
    population,
    generation,
    evaluations
):

    fitness_values = np.array([
        individual.fitness.values[0]
        for individual in population
    ])

    return {
        "generation": generation,
        "best_loss": fitness_values.min(),
        "average_loss": fitness_values.mean(),
        "worst_loss": fitness_values.max(),
        "std_loss": fitness_values.std(),
        "evaluations": evaluations
    }


# evolutionary loop
def run_evolution(
    env,
    population_size=POPULATION_SIZE,
    generations=GENERATIONS,
    seed=42,
    lambda_fn=LAMBDA_FN,
    lambda_fp=LAMBDA_FP,
    verbose=True
):

    # Reproducibility for DEAP operators
    random.seed(seed)

    toolbox = create_toolbox(
        env,
        seed=seed,
        lambda_fn=lambda_fn,
        lambda_fp=lambda_fp
    )

    # Initialize population
    population = toolbox.population(
        n=population_size
    )

    history = []

    # Evaluate initial population
    evaluations = evaluate_population(
        population,
        toolbox
    )

    total_evaluations = evaluations

    history.append(
        population_statistics(
            population,
            generation=0,
            evaluations=evaluations
        )
    )

    # Evolutionary loop
    for generation in range(
        1,
        generations + 1
    ):

        # 1. Preserve elite individuals
        elite = tools.selBest(
            population,
            k=ELITE_SIZE
        )

        elite = [
            toolbox.clone(individual)
            for individual in elite
        ]

        # 2. Select parents
        offspring = toolbox.select(
            population,
            k=population_size - ELITE_SIZE
        )

        # 3. Clone selected parents
        offspring = [
            toolbox.clone(individual)
            for individual in offspring
        ]

        # 4. Apply crossover
        for child1, child2 in zip(
            offspring[::2],
            offspring[1::2]
        ):

            if random.random() < CROSSOVER_PROB:

                toolbox.mate(
                    child1,
                    child2
                )

                del child1.fitness.values
                del child2.fitness.values

        # 5. Apply mutation
        for individual in offspring:

            if random.random() < MUTATION_PROB:

                toolbox.mutate(individual)

                del individual.fitness.values

        # 6. Evaluate modified offspring
        evaluations = evaluate_population(
            offspring,
            toolbox
        )

        total_evaluations += evaluations

        # 7. Construct next generation
        population = elite + offspring

        # 8. Record statistics
        stats = population_statistics(
            population,
            generation,
            evaluations
        )

        history.append(stats)

        if verbose and (
            generation % 10 == 0
            or generation == 1
        ):

            print(
                f"Generation {generation:03d} | "
                f"Best: {stats['best_loss']:.4f} | "
                f"Average: {stats['average_loss']:.4f}"
            )

    # Extract best individual
    best_individual = tools.selBest(
        population,
        k=1
    )[0]

    return {
        "best_individual": list(best_individual),
        "best_fitness": best_individual.fitness.values[0],
        "history": pd.DataFrame(history),
        "total_evaluations": total_evaluations
    }


# Without random search, we cannot establish whether improvement comes from evolutionary 
# operators or simply from evaluating many candidate policies.
def run_random_search(
    env,
    evaluation_budget,
    seed=42,
    lambda_fn=50,
    lambda_fp=5
):

    rng = np.random.default_rng(seed)

    best_individual = None

    best_loss = float("inf")

    history = []

    for iteration in range(evaluation_budget):

        individual = generate_chromosome(rng)

        loss = fitness_function(
            individual,
            env,
            lambda_fn=lambda_fn,
            lambda_fp=lambda_fp
        )[0]

        if loss < best_loss:

            best_loss = loss

            best_individual = individual.copy()

        history.append({
            "evaluation": iteration + 1,
            "best_loss": best_loss
        })

    return {
        "best_individual": best_individual,
        "best_fitness": best_loss,
        "history": pd.DataFrame(history),
        "total_evaluations": evaluation_budget
    }