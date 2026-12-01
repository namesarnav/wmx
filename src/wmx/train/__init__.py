from wmx.train import baselines, continuous_wm, crafter, frozenlake, sokoban_wm, tabular

RUNNERS = {"frozenlake": frozenlake.run, "tabular": tabular.run, "sokoban_wm": sokoban_wm.run,
           "continuous_wm": continuous_wm.run, "crafter": crafter.run, "sac": baselines.run_sac}
