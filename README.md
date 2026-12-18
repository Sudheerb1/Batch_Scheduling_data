# Batch_Scheduling_data
This repository contains the Python programs used to run the experiments in the paper. All instances without any interdependencies are present in instances_Nodep_data.zip, and the instances with interdependencies are present in instances_dep_data.zip.
Similarly, the files Batch_Scheduling_No_dep_allinstances.py and Batch_Scheduling_No_dep_RLT_allinstances.py run the Big-M and RLT formulations of the flexible batch scheduling problem without interdependencies, and Batch_Scheduling_Dependencies_allinstances.py and Batch_Scheduling_Dependencies_RLT_allinstances.py run the formulations with interdependencies.
Batch_Scheduling_Heuristic_Nodep.py and Batch_Scheduling_Heuristic_dep.py provide the heuristic utilized to find the feasible solutions for the instances.
All the valid inequality formulations are in Batch_Scheduling_No_dep_RLT_Valid_Inequalities.py and Batch_Scheduling_Dependencies_RLT_Valid_Inequalities.py.
Lastly, all the sensitivity analysis are done by running Batch_Nodep_Sensitivity_CU.py, Batch_Nodep_Sensitivity_CI.py, and Batch_dep_Sensitivity_CU.py
