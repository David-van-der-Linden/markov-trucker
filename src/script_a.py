# %% setup (imports and parameters)

import numpy as np

# parameters
nr_of_cities = 3
iter_nr = 10000
T = 4  # nr_of_days
m_lower = 100  # lower bound on distance between cities
m_upper = 1500  # upper bound on distance between cities

# random generation
# randomness setup
rng = np.random.default_rng(12345)  # using this command, the seed for RNG is the every time the code is run

# rho
rho = rng.random(size=nr_of_cities)

# m
m = rng.random((nr_of_cities, nr_of_cities)) * (m_upper - m_lower) + m_lower
for i in range(nr_of_cities):
    m[i, i] = 0

# lmd (meaning lambda from the assigment document) = parameters of the Poisson distribution
lmd = np.zeros([nr_of_cities, nr_of_cities])
for i in range(nr_of_cities):
    for j in range(nr_of_cities):
        lmd[i, j] = 2 * rho[i] * (1 - rho[j])

# r
r = np.zeros([nr_of_cities, nr_of_cities])
max_r = 0
for i in range(nr_of_cities):
    for j in range(nr_of_cities):
        r[i, j] = rho[i] * m[i, j]
        if max_r < r[i, j]:
            max_r = r[i, j]

# c
c = 1.2 * m

# matrix containing the probabilities that the demand is equal to 0
PX0 = np.zeros([nr_of_cities, nr_of_cities])
for i in range(nr_of_cities):
    for j in range(nr_of_cities):
        PX0[i, j] = np.exp(-lmd[i, j])


# function for the generation of demands
# idea: 1. draw random numbers for each state
# 2. compare if this number is smaller than P(k = 0) (the probability that there is 0 demand).
# if it is, x = 0. If it is larger, x = 1.
# This logic is realized by taking "rand - P(k = 0)" and rounding the result up.
def demand(i):
    rands = rng.random(size=nr_of_cities)  # draw a random number for each state
    x = np.zeros(nr_of_cities)
    for k in range(nr_of_cities):
        x[k] = np.ceil(rands[k] - PX0[i, k])  # subtract the P(k = 0) from the random number, and round the result up.
    return x


# %% the meat
# 1
# initial value function
# initialize all value functions with a high estimate, as if a maximum reward
# is obtained in each state.
V_0 = np.zeros([nr_of_cities, T + 1])
for i in range(nr_of_cities):
    for j in range(T):
        V_0[i, j] = (T - j) * max_r

V = V_0.copy()  # storing for bug testing purposes

# most iterations
# derived from lecture 9, slide 24. Numbers 2, 3a, etc. indicate which step on the slide is taken.
for n in range(iter_nr):
    a = 10 / (9 + n + 1)  # a short for alpha_n-1 from the assigment

    i = 0  # starting city
    for t in range(T):
        # 2
        x = demand(i)

        # 3a
        best_c = 0  # initial best city, it might change at [1] (couple of lines further)
        v_best = x[0] * r[i, 0] - (1 - x[0]) * c[i, 0] + V[0, t + 1]  # initial best, it might change at [1]

        for j in range(1, nr_of_cities):
            # v_hat^n_t = max_j{x * r - (1 - x) * c + V^n-1_t+1}
            v = x[j] * r[i, j] - (1 - x[j]) * c[i, j] + V[j, t + 1]

            if v > v_best:  # [1]
                v_best = v
                best_c = j

        # 3b
        # V stands for V_bar^n if on the left and for V_bar^n-1 if on the right
        V[best_c, t] = (1 - a) * V[best_c, t] + a * v_best
        # V_bar^n_t = V_bar^n-1_t for others is by default

        # 3c
        i = best_c  # state transition

print(" ")
print("###################")
print(" ")
print("r: ", r)
print("c: ", c)
print("PX0: ", PX0)
print("V: ", V)
print("V_0: ", V_0)
