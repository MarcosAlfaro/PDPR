from sklearn.decomposition import PCA
import torch
from torch.utils.data import DataLoader
import numpy as np
import datasets_cold
from sklearn.neighbors import KDTree
from utils.models import load_model
from utils.misc_functions import select_device
from utils.cold import get_cond_ilum, envs_COLD
from utils.eval_functions import get_distance_threshold
from utils.img_process_functions import select_tf
from eval.tests import build_vm
from config import PARAMS
from utils.train_functions import make_deterministic


device = select_device()
tf = select_tf(model=PARAMS.model)
env = "FR_A"
make_deterministic(42)

saved_models_dir = f"{PARAMS.saved_models_path}/EXP03_COLD/"
state_dict_path_RGB, state_dict_path_depth = None, None
#state_dict_path_RGB, state_dict_path_depth = f"{saved_models_dir}RGB/net.pth", f"{saved_models_dir}{prep_method}/net.pth"
net_RGB = load_model(model=PARAMS.model, backbone=PARAMS.backbone, embedding_size=PARAMS.embedding_size, 
                    state_dict_path=state_dict_path_RGB, device=device)
net_RGB.eval()
state_dict_path_depth = None
net_depth = load_model(model=PARAMS.model, backbone=PARAMS.backbone, embedding_size=PARAMS.embedding_size, 
                    state_dict_path=state_dict_path_depth, device=device)
net_depth.eval()

for n in PARAMS.pca_values:

    print(f"TEST PCA: Num. components = {n}\n\n")

    pca = PCA(n_components=n)

    with torch.no_grad():

        for env in envs_COLD:
            print(f"Environment: {env}\n")
            condIlum = get_cond_ilum(env)
            recall_at_1, recall_at_n = np.zeros(len(condIlum)), np.zeros(len(condIlum))

            """VISUAL MODEL"""

            vmRGBDataset = datasets_cold.Database_wo_Fusion(env=env, input_type="RGB", tf=tf)
            vmRGBDataloader = DataLoader(vmRGBDataset, shuffle=False, num_workers=4, batch_size=1, pin_memory=True)

            vmDepthDataset = datasets_cold.Database_wo_Fusion(env=env, input_type="DEPTH_COLOR", tf=tf)
            vmDepthDataloader = DataLoader(vmDepthDataset, shuffle=False, num_workers=4, batch_size=1, pin_memory=True)

            desc_RGB, coordsVM, treeCoordsVM = build_vm(net_RGB, vmRGBDataloader)
            desc_d, _, _ = build_vm(net_depth, vmDepthDataloader)

            descVM = torch.cat((desc_RGB, desc_d), dim=-1).cpu().detach().numpy()

            pca.fit(descVM)
            descPCA = pca.transform(descVM)
            treeDescVM = KDTree(descPCA, leaf_size=2)

            """TEST"""

            for ilum in condIlum:
                idxIlum = condIlum.index(ilum)

                print(f"Test {ilum}")

                testDataset = datasets_cold.Test_LF(il=ilum, env=env, input_type="DEPTH_COLOR")
                testDataloader = DataLoader(testDataset, num_workers=4, batch_size=1, shuffle=False, pin_memory=True)

                coordsMapTest = []
                for i, data in enumerate(testDataloader, 0):
                    
                    img_RGB, img_d, coordsImgTest = data[0].to(device), data[1].to(device), data[2].detach().numpy()[0]
                         
                    out_RGB, out_d = net_RGB(img_RGB), net_depth(img_d)
                    output = torch.cat((out_RGB, out_d), dim=-1).cpu().detach().numpy()

                    descTestPCA = pca.transform(output.reshape(1, -1))

                    _, indexes = treeDescVM.query(descTestPCA.reshape(1, -1), k=len(coordsVM))
                    idxDesc = indexes[0]

                    geomDistances, idxGeom = treeCoordsVM.query(coordsImgTest.reshape(1, -1), k=len(coordsVM))
                    idxMinReal = idxGeom[0][0]

                    coordsClosestImg = coordsVM[idxMinReal]

                    n = int(np.floor(len(coordsVM)/100))
                    for k in range(n):
                        coordsPredictedImg = coordsVM[idxDesc[k]]
                        errorDist = np.linalg.norm(coordsImgTest - coordsPredictedImg)
                        if errorDist <= get_distance_threshold(env):
                            break
                        k += 1
                
                    if k == 0:
                        recall_at_1[idxIlum] += 1
                    if k < np.floor(len(coordsVM)/100):
                        recall_at_n[idxIlum] += 1
                    
                recall_at_1[idxIlum] *= 100 / len(testDataloader)
                recall_at_n[idxIlum] *= 100 / len(testDataloader)

                print(f"Env: {env}, ilum: {ilum}, R@1: {recall_at_1[idxIlum]} %, R@N: {recall_at_n[idxIlum]} %")

            avg_recall_at_1, avg_recall_at_n = np.average(recall_at_1, axis=0), np.average(recall_at_n, axis=0)
            print(f"Env: {env} Avg. R@1: {avg_recall_at_1} %, Avg. R@N: {avg_recall_at_n} %\n")

