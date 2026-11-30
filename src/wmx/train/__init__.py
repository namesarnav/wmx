from wmx.train import baselines, crafter, frozenlake, pendulum_wm, sokoban, sokoban_wm, tabular, vector

RUNNERS = {"frozenlake": frozenlake.run, "crafter": crafter.run, "vector": vector.run, "sac": baselines.run_sac,
           "ppo": baselines.run_ppo, "iql": baselines.run_iql, "sokoban": sokoban.run, "tabular": tabular.run,
           "sokoban_wm": sokoban_wm.run, "pendulum_wm": pendulum_wm.run}
