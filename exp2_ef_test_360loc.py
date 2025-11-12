import torch
from torch.utils.data import DataLoader
import os
import csv
import numpy as np
import datasets_360loc
from utils.models import load_model_ef
from utils.misc_functions import create_path, select_device
from utils._360loc import build_row_results_csv, build_header_results_csv, envs_360loc, trainSeq_360loc, condIlum_360loc
from utils.eval_functions import get_avg_results_env_cold, get_glob_results_cold, compute_recalls_from_pkl
from utils.img_process_functions import select_tf
from eval.tests import build_vm, get_predictions
from config import PARAMS

device = select_device()
csvDir = create_path(f"{PARAMS.csv_path}Results/")
tf = select_tf(model=PARAMS.model)


with open(csvDir + "/EXP02_EF_360Loc.csv", 'w', newline='') as file:
    writer = csv.writer(file)
    writer.writerow(build_header_results_csv(["EF Method"]))

    ef_methods = ["6_channels", "4_channels", "3_channels_RH_GS_BV", "3_channels_RGD", "3_channels_RG_BD"]
    savedModelsDir = f"{PARAMS.saved_models_path}/EXP02_360LOC/"

    for method in ef_methods:

        print(f"Method: {method}\n")
        state_dict_path = None
        #state_dict_path = f"{savedModelsDir}{method}/net.pth"
        net = load_model_ef(pretrained_model=PARAMS.model, num_channels=int(method[0]), weightDir=state_dict_path).to(device)
        net.eval()

        rowCSV = [method]
        recall_at_1, recall_at_n = [], []

        with torch.no_grad():

            for env in envs_360loc:

                condIlum = condIlum_360loc[envs_360loc.index(env)]
    
                vmDataset = datasets_360loc.Database_EF(env=env, ef_method=method, il=trainSeq_360loc[envs_360loc.index(env)], tf=tf)
                vmDataloader = DataLoader(vmDataset, shuffle=False, num_workers=0, batch_size=1)

                print(f"Test Environment: {env}\n")
                descriptorsVM, coordsVM, treeCoords = build_vm(model=net,  dataloader=vmDataloader)

                for ilum in condIlum:
                    print(f"Test {ilum}")
                    idxIlum = condIlum.index(ilum)

                    testDataset = datasets_360loc.Test_EF(il=ilum, env=env, ef_method=method, tf=tf)
                    testDataloader = DataLoader(testDataset, num_workers=0, batch_size=1, shuffle=False)

                    pkl_path = f"PKL_FILES/EF/{method}/{env}_{ilum}.pkl"
                    if not os.path.exists(pkl_path) or PARAMS.override == True:
                        create_path(os.path.dirname(pkl_path))
                        get_predictions(pkl_path=pkl_path, model=net, testDataloader=testDataloader, 
                                        descriptorsVM=descriptorsVM,
                                        treeCoords=treeCoords, coordsVM= coordsVM, env=env, device=device)
                    r1, rn = compute_recalls_from_pkl(pkl_path=pkl_path)
                    recall_at_1.append(r1)
                    recall_at_n.append(rn)
                    print(f"Env: {env}, ilum: {ilum}, R@1 = {r1}, R@1% = {rn}")

                avg_r1, avg_rn = get_avg_results_env_cold(recall_at_1[len(recall_at_1)-len(condIlum):], 
                                                          recall_at_n[len(recall_at_n)-len(condIlum):])
                recall_at_1.append(avg_r1)
                recall_at_n.append(avg_rn)
                print(f"Env: {env} Average, R@1 = {avg_r1}, R@N = {avg_rn}\n")

            glob_r1, glob_rn = get_glob_results_cold(recall_at_1, recall_at_n)
            print(f"Global Average R@1 = {glob_r1}, R@N = {glob_rn}\n")
            recall_at_1.append(glob_r1)
            recall_at_n.append(glob_rn)
        rowCSV = build_row_results_csv(rowCSV, recall_at_1, recall_at_n)
        writer.writerow(rowCSV)