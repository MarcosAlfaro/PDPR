import torch
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
import os
import csv
import numpy as np
import datasets_cold
from utils.functions import create_path, load_model_ef, get_loss_metric, get_cond_ilum
from tests import test_vpr1, visual_model_mf
from models import CosPlace_MF
#from main import VPRModel

# if the computer has cuda available, we will use cuda, else, cpu will be used
device = torch.device("cuda:0" if torch.cuda.is_available() else 'cpu')
print('Using device:', device)


# parameter definition
csvDir = create_path(os.path.join("CSV", "RESULTS", "LATE_FUSION"))
# tf = transforms.Compose([transforms.ToTensor(), transforms.Resize((322, 322))]) #mixvpr->320,320, salad->518,518, anyloc->518,518
tf = transforms.ToTensor()

envs = ["FR_A", "FR_B", "SA_A", "SA_B"]
enc = "vitl"


with open(csvDir + "/Late_fusion_COLD.csv", 'w', newline='') as file:
    writer = csv.writer(file)
    writer.writerow(["Preprocessing Method", "LF Method",
                     "R@1 FR-A Cl", "R@1 FR-A Ni", "R@1 FR-A Su", "R@1 FR-B Cl", "R@1 FR-B Su",
                     "R@1 SA-A Cl", "R@1 SA-A Ni", "R@1 SA-B Cl", "R@1 SA-B Ni", "R@1 SA-B Su"])

    preprocessing_methods = ["DEPTH_COLOR"]
    savedModelsDir = f"/home/arvc/Marcos/INVESTIGACION/0_SAVED_MODELS/FUSION_RGBD/LF/"

    for prep_method in preprocessing_methods:

        print(f"Method: {prep_method}\n")
        net = CosPlace_MF()

        #net_depth = torch.hub.load(repo_or_dir="gmberton/cosplace", model="get_trained_model", backbone="VGG16", fc_output_dim=512)

        #net_RGB = torch.load(f"/home/arvc/Marcos/INVESTIGACION/0_SAVED_MODELS/DEPTH_LOC/CosPlace/RGB/512/net_it19", map_location=device, weights_only=False)
        #weights_RGB = torch.load(f"{savedModelsDir}/RGB/model.pth", map_location=device)
        #weights_depth = torch.load(f"{savedModelsDir}{prep_method}/model.pth", map_location=device)

        """MixVPR
        net_RGB = VPRModel(backbone_arch='resnet50',
                               layers_to_crop=[4],
                               agg_arch='MixVPR',
                               agg_config={'in_channels': 1024,
                                           'in_h': 20,
                                           'in_w': 20,
                                          'out_channels': 1024,
                                           'mix_depth': 4,
                                           'mlp_ratio': 1,
                                           'out_rows': 4},
                               ).to(device)
        net_depth = net_RGB
                #
        state_dict = torch.load(
            '/home/arvc/Marcos/INVESTIGACION/0_SAVED_MODELS/0_OTHERS_WORK/MIXVPR/resnet50_MixVPR_4096_channels(1024)_rows(4).ckpt')
        net_RGB.load_state_dict(state_dict)
        net_depth.load_state_dict(state_dict)
        """

        """SALAD
        net_RGB = torch.hub.load("serizba/salad", "dinov2_salad").to(device)
        net_depth = torch.hub.load("serizba/salad", "dinov2_salad").to(device)
        """
        """AnyLoc
        net_RGB = torch.hub.load("AnyLoc/DINO", "get_vlad_model",
                                 backbone="DINOv2", domain="indoor", device="cuda")
        net_depth = torch.hub.load("AnyLoc/DINO", "get_vlad_model",
                                   backbone="DINOv2", domain="indoor", device="cuda")
        """
        net = net.float().to(device)


        rowCSV = [prep_method]

        net.eval()

        with torch.no_grad():
    
            for env in envs:

                condIlum = get_cond_ilum(env)

                vmDataset = datasets_cold.VisualModel_LF(env=env, method=prep_method, enc="vitl", transform=tf)
                vmDataloader = DataLoader(vmDataset, shuffle=False, num_workers=0, batch_size=1)

                print(f"Test Environment: {env}\n")

                recall_at_1 = np.zeros((len(condIlum), 1))
                descriptorsVM, coordsVM, treeCoords = visual_model_mf(model=net, dataloader=vmDataloader)

                for ilum in condIlum:
                    print(f"Test {ilum}")
                    idxIlum = condIlum.index(ilum)

                    testDataset = datasets_cold.Test_LF(il=ilum, env=env, method=prep_method, enc="vitl", transform=tf)
                    testDataloader = DataLoader(testDataset, num_workers=0, batch_size=1, shuffle=False)

                    # mapDir = create_path(f"FIGURES/EXP1/{env}/{ilum}")
                    resultsTest = test_vpr1(models=net, testDataloader=testDataloader, descriptorsVM=descriptorsVM,
                                          treeCoords=treeCoords, coordsVM= coordsVM,
                                          env=env, ilum=ilum,results=["recall_at_1"], middle_fusion=True, graphics=[], mapDir="", lf_method="concat")
                    recall_at_1[idxIlum] = resultsTest[0]

                    rowCSV.append(f"{resultsTest[0]:.4f}")

                avg_recall_at_1 = np.average(recall_at_1)
                print(f"Env: {env}, R@1 = {avg_recall_at_1}\n")

        writer.writerow(rowCSV)
