import torch
from torch.utils.data import DataLoader
import torch.nn.functional as F
import numpy as np
import os
import sys
import datasets_360loc
import utils.losses as losses
from utils.models import load_model, MonolayerPerceptron, MLP_2layers
from utils.misc_functions import create_path, select_device
from utils._360loc import envs_360loc, trainSeq_360loc, condIlum_360loc
from utils.eval_functions import get_distance_threshold
from utils.img_process_functions import select_tf
from eval.tests import build_vm
from config import PARAMS
from utils.train_functions import make_deterministic

device = select_device()
tf = select_tf(model=PARAMS.model)
env = "atrium"

trainDataset = datasets_360loc.Train_MLP()
trainDataloader = DataLoader(trainDataset, shuffle=False, num_workers=0, batch_size=16)

vmDataset_RGB = datasets_360loc.Database_LF(env=env, input_type="RGB", tf=tf, il=trainSeq_360loc[envs_360loc.index(env)])
vmDataloader_RGB = DataLoader(vmDataset_RGB, shuffle=False, num_workers=0, batch_size=1)

vmDataset_d = datasets_360loc.Database_LF(env=env, input_type="DEPTH_COLOR", tf=tf, il=trainSeq_360loc[envs_360loc.index(env)])
vmDataloader_d = DataLoader(vmDataset_d, shuffle=False, num_workers=0, batch_size=1)


"""NETWORK TRAINING"""

savedModelsDir = f"{PARAMS.saved_models_path}/EXP03_360LOC/"
sizeRGB, sizeDepth = PARAMS.embedding_size, PARAMS.embedding_size

make_deterministic(42)
criterion = losses.get_loss(PARAMS.loss)
if criterion == -1:
    sys.exit()

layers = PARAMS.perceptron_architecture  # Example: [1024, 512] or [1024, 512, 256]
if len(layers) == 2:
    net = MonolayerPerceptron(in_dim=sizeRGB + sizeDepth, out_dim=layers[1]).to(device)
    architecture_str = str(layers[0]) + str(layers[1])
elif len(layers) == 3:
    net = MLP_2layers(in_dim=sizeRGB + sizeDepth, out_dim=layers[2], mid_dim=layers[1]).to(device)
    architecture_str = str(layers[0]) + str(layers[1]) + str(layers[2])
else:
    raise ValueError("The MLP must have 2 or 3 layers")

net_mlp_dir = create_path(f"{savedModelsDir}MLP_{architecture_str}/")

optimizer = torch.optim.SGD(net.parameters(), lr=0.001, momentum=0.9)

print(f"\nTRAIN MLP, architecture: {architecture_str}")

state_dict_path_RGB, state_dict_path_depth = None, None
#state_dict_path_RGB, state_dict_path_depth = f"{savedModelsDir}RGB/net.pth", f"{savedModelsDir}{prep_method}/net.pth"
net_RGB = load_model(model=PARAMS.model, backbone=PARAMS.backbone, embedding_size=PARAMS.embedding_size, 
                    state_dict_path=state_dict_path_RGB, device=device)
net_RGB.eval()
state_dict_path_depth = None
net_depth = load_model(model=PARAMS.model, backbone=PARAMS.backbone, embedding_size=PARAMS.embedding_size, 
                    state_dict_path=state_dict_path_depth, device=device)
net_depth.eval()

for i, data in enumerate(trainDataloader, 0):

    anc_RGB, pos_RGB, neg_RGB, anc_d, pos_d, neg_d = data
    anc_RGB, pos_RGB, neg_RGB = anc_RGB.float().to(device), pos_RGB.float().to(device), neg_RGB.float().to(device)
    anc_d, pos_d, neg_d = anc_d.float().to(device), pos_d.float().to(device), neg_d.float().to(device)

    optimizer.zero_grad()
    
    with torch.no_grad():
        outRGB1, outRGB2, outRGB3 = net_RGB(anc_RGB), net_RGB(pos_RGB), net_RGB(neg_RGB)
        outDepth1, outDepth2, outDepth3 = net_depth(anc_d), net_depth(pos_d), net_depth(neg_d)

    input1, input2, input3 = torch.cat((outRGB1, outDepth1), dim=1), torch.cat((outRGB2, outDepth2), dim=1), \
                                torch.cat((outRGB3, outDepth3), dim=1)

    output1, output2, output3 = net(input1), net(input2), net(input3)

    loss = criterion(output1, output2, output3, PARAMS.margin)
    loss.backward()

    optimizer.step()

    if i == int(PARAMS.num_iterations_mlp/PARAMS.batch_size):
        break

netName = os.path.join(net_mlp_dir, "net_" + architecture_str)
torch.save(net, netName)

net.eval()
with torch.no_grad():

    for env in envs_360loc:
        print(f"\nEnvironment: {env}\n")
        vmDataset_RGB = datasets_360loc.Database_wo_Fusion(env=env, input_type="RGB", tf=tf, il=trainSeq_360loc[envs_360loc.index(env)])
        vmDataloader_RGB = DataLoader(vmDataset_RGB, shuffle=False, num_workers=0, batch_size=1)

        vmDataset_d = datasets_360loc.Database_wo_Fusion(env=env, input_type="DEPTH_COLOR", tf=tf, il=trainSeq_360loc[envs_360loc.index(env)])
        vmDataloader_d = DataLoader(vmDataset_d, shuffle=False, num_workers=0, batch_size=1)
        condIlum = condIlum_360loc[envs_360loc.index(env)]

        """VISUAL MODEL"""
        desc_RGB, coordsVM, treeCoordsVM = build_vm(net_RGB, vmDataloader_RGB)
        desc_d, _, _ = build_vm(net_depth, vmDataloader_d)

        descVM = []
        descRGBd = torch.cat((desc_RGB, desc_d), dim=1)
        for i in range(len(vmDataloader_RGB)):
            output = net(descRGBd[i, :])
            descVM.append(output)
        descVM = torch.squeeze(torch.stack(descVM)).to(device)

        """TEST"""
        recall_at_1, recall_at_n = [], []

        for ilum in condIlum:
            idxIlum = condIlum.index(ilum)

            print(f"Test {ilum}")

            testDataset = datasets_360loc.Test_LF(il=ilum, env=env, input_type="DEPTH_COLOR", tf=tf)
            testDataloader = DataLoader(testDataset, num_workers=0, batch_size=1, shuffle=False)

            r1, rn = 0, 0

            for i, data in enumerate(testDataloader, 0):
                img_RGB, img_d, coordsImgTest = data[0].to(device), data[1].to(device), data[2].detach().numpy()[0]

                out_RGB, out_d = net_RGB(img_RGB), net_depth(img_d)
                descRGBd = torch.cat((out_RGB, out_d), dim=-1)
                output = net(descRGBd)

                distances = F.pairwise_distance(output, descVM).reshape(1, -1)
                idxDesc = torch.argsort(F.pairwise_distance(output, descVM), descending=False).cpu().numpy()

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
                    r1 += 1
                if k < n:
                    rn += 1

            r1 *= 100 / len(testDataloader)
            rn *= 100 / len(testDataloader)  

            recall_at_1.append(r1)
            recall_at_n.append(rn)

            print(f"Env: {env}, ilum: {ilum} R@1: {r1} %, R@N: {rn} %\n")

        avg_r1, avg_rn = np.average(np.array(recall_at_1), axis=0), np.average(np.array(recall_at_n), axis=0)
        print(f"\nEnv {env}, Avg. Recall@1: {avg_r1} %, Avg. Recall@N: {avg_rn} %\n")
