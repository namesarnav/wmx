from wmx.train import baselines, crafter, frozenlake, pendulum_wm, sokoban_wm, tabular

RUNNERS = {"frozenlake": frozenlake.run, "crafter": crafter.run, "sac": baselines.run_sac, "tabular": tabular.run,
           "sokoban_wm": sokoban_wm.run, "pendulum_wm": pendulum_wm.run}
