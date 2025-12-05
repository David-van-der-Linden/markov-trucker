# %% setup (imports and parameters)

import numpy as np

# parameters
nr_of_cities = 3
T = 4 # nr_of_days
m_lower = 100
m_uper = 1500

# random generation
# randomness setup
rng = np.random.default_rng(12345)

# rho
rho = rng.random(size=nr_of_cities)
# print("rho= ", rho)

# m
m = rng.random((nr_of_cities, nr_of_cities)) * (m_uper - m_lower) + m_lower
for i in range(nr_of_cities):
    m[i, i] = 0
# print("m= ", m)

# lmd (meaning lambda from the assigment document)
lmd = np.zeros([nr_of_cities, nr_of_cities])
for i in range(nr_of_cities):
    for j in range(nr_of_cities):
        lmd[i, j] = 2 * rho[i] * (1 - rho[j])
# print("lmd:", lmd)

# r
r = np.zeros([nr_of_cities, nr_of_cities])
max_r = 0
for i in range(nr_of_cities):
    for j in range(nr_of_cities):
        r[i, j] = rho[i] * m[i, j]
        if max_r < r[i, j]:
            max_r = r[i, j]
# print("r: ", r)
print("max_r: ", max_r)

# c
c = 1.2 * m
# print("m:", m)
# print("c: ", c)
# %% the meat
V_0 = np.zeros([nr_of_cities, T + 1])
for i in range(nr_of_cities):
    for j in range(T):
        V_0[i, j] = (T-j) * max_r
# print("V_0: ", V)

V = V_0.copy()

