import torch
import random
import os
import csv
import wandb
import sys
import numpy as np
from torch.utils.data import DataLoader
from sklearn.neighbors import KDTree
import utils.losses as losses
from utils.functions import get_cond_ilum, load_model_ef
from tests import test_GL, visual_model
import datasets_cold
from trials.conv_adapter import ConvAdapter


def create_path(directory):
    if not os.path.exists(directory):
        os.makedirs(directory, exist_ok=True)
    return directory

device = torch.device('cuda:0' if torch.cuda.is_available() and torch.cuda.device_count() > 0 else 'cpu')
print('Using device:', device)

csvDir = create_path(os.path.join("CSV", "EF", "TRAIN_DATA"))

envs = ["FR_A"]
enc = "vitl"


"""NETWORK TRAINING"""

with open(f"{csvDir}/LF_COLD.csv", 'w', newline='') as file:
    writer = csv.writer(file)
    writer.writerow(["Method", "Iteration", "R@1 Cloudy", "R@1 Night", "R@1 Sunny", "R@1 Avg."])

    lossFunction = "batch hard"
    margin = 0.25
    N = 16

    baseModelDir = create_path("/home/arvc/Marcos/INVESTIGACION/0_SAVED_MODELS/FUSION_RGBD/LF/")
    methodsList = ["DEPTH_COLOR"]
    

    print("Training Late Fusion COLD database\n")

    for method in methodsList:

        vmDataset = datasets_cold.VisualModel_wo_Fusion_wo_Net_Adaptation(method=method, enc=enc)
        vmDataloader = DataLoader(vmDataset, shuffle=False, num_workers=0, batch_size=1)

        if methodsList.index(method) == 0:
            coordsVM = []
            for i, vmData in enumerate(vmDataloader, 0):
                _, coords = vmData
                coordsVM.append(coords.detach().numpy()[0])
            treeCoordsVM = KDTree(coordsVM, leaf_size=2)

        criterion = losses.get_loss(lossFunction)
        if criterion == -1:
            sys.exit()

        trainDataset = datasets_cold.Train_LF(method=method, enc=enc)
        trainDataloader = DataLoader(trainDataset, shuffle=False, num_workers=0, batch_size=N)

        netDir = create_path(os.path.join(baseModelDir, method))

        net = torch.hub.load(repo_or_dir="gmberton/cosplace", model="get_trained_model", backbone="VGG16", fc_output_dim=512)
        net = net.float().to(device).eval()
        convAdapter = ConvAdapter(in_channels=3, out_channels=3, kernel_size=3).float().to(device)

        # Mantener semillas fijas
        torch.manual_seed(42)
        torch.cuda.manual_seed(42)
        torch.cuda.manual_seed_all(42)  
        np.random.seed(42)
        random.seed(42)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

        print(f"Late fusion, Method: {method}\n")

        bestRecall = 0

        optimizer = torch.optim.SGD(net.parameters(), lr=0.001, momentum=0.9)

        for i, data in enumerate(trainDataloader, 0):

            anc, pos, neg = data
            anc, pos, neg =  anc.float().to(device), pos.float().to(device), neg.float().to(device)

            optimizer.zero_grad()
            in1, in2, in3 = convAdapter(anc), convAdapter(pos), convAdapter(neg)
            output1, output2, output3 = net(in1), net(in2), net(in3)

            loss = criterion(output1, output2, output3, margin)
            loss.backward()

            optimizer.step()

            if i % int(len(trainDataloader) / 20) == 0 and i > 0:

                print(f"\nIt{i}, Loss:{loss}")

                net.eval()

                with torch.no_grad():

                    env = "FR_A"
                    condIlum = get_cond_ilum(env)
                    recall_at_1 = np.zeros((len(condIlum), 1))

                    descriptorsVM, coordsVM, treeCoords = visual_model(model=net, dataloader=vmDataloader)
                    for ilum in condIlum:
                        #print(f"Test {ilum}")
                        idxIlum = condIlum.index(ilum)

                        testDataset = datasets_cold.Test_wo_Fusion_wo_Net_Adaptation(il=ilum, env=env, method=method, enc=enc)
                        testDataloader = DataLoader(testDataset, num_workers=0, batch_size=1, shuffle=False)

                        resultsTest = test_GL(model=net, testDataloader=testDataloader, descriptorsVM=descriptorsVM,
                                            treeCoords=treeCoords, coordsVM=coordsVM,
                                            env=env, ilum=ilum, results=["recall_at_1"],
                                            graphics=[], mapDir="")
                        recall_at_1[idxIlum] = resultsTest[0]

                    avg_recall_at_1 = np.average(recall_at_1)
                    print(f"Env: {env}, R@1 = {avg_recall_at_1}\n")

                    if avg_recall_at_1 > bestRecall:
                        bestRecall = avg_recall_at_1
                        netName = os.path.join(netDir, f"model.pth")
                        torch.save(net.state_dict(), netName)
                        print("Modelo guardado")
                        writer.writerow([method, str(i + 1), recall_at_1[0][0], recall_at_1[1][0], recall_at_1[2][0], avg_recall_at_1])

                net.train(True)

        print(f"Training finished, Best Recall: {bestRecall}")
        net.eval()
        condIlum = get_cond_ilum(env)
        recall_at_1, geomError = np.zeros((len(condIlum), 1)), np.zeros((len(condIlum), 1))

        with torch.no_grad():
            descriptorsVM, coordsVM, treeCoords = visual_model(model=net, dataloader=vmDataloader)
            for ilum in condIlum:
                # print(f"Test {ilum}")
                idxIlum = condIlum.index(ilum)

                testDataset = datasets_cold.Test_wo_Fusion_wo_Net_Adaptation(il=ilum, env=env, method=method, enc=enc)
                testDataloader = DataLoader(testDataset, num_workers=0, batch_size=1, shuffle=False)

                resultsTest = test_GL(model=net, testDataloader=testDataloader, descriptorsVM=descriptorsVM,
                                    treeCoords=treeCoords, coordsVM=coordsVM,
                                    env=env, ilum=ilum, results=["recall_at_1"],
                                    graphics=[], mapDir="")
                recall_at_1[idxIlum] = resultsTest[0]

            avg_recall_at_1 = np.average(recall_at_1)
            print(
                f"Env: {env}, R@1 = {avg_recall_at_1}\n")

            if avg_recall_at_1 > bestRecall:
                bestRecall = avg_recall_at_1
                netName = os.path.join(netDir, f"model.pth")
                torch.save(net.state_dict(), netName)
                print("Modelo guardado")
                writer.writerow([method, "End", recall_at_1[0][0], recall_at_1[1][0], recall_at_1[2][0], avg_recall_at_1])
