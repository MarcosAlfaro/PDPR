import pickle
import torch
import numpy as np
from sklearn.neighbors import KDTree
import torch.nn.functional as F
from utils.eval_functions import get_distance_threshold
from utils.functions import get_img_path_from_index



def build_vm(model, dataloader, device="cuda"):
    coordsVM, descriptorsVM = [], []
    model.eval()
    with torch.no_grad():
        for _, vmData in enumerate(dataloader, 0):
            img, imgCoords = vmData
            img, imgCoords = vmData[0].float().to(device), vmData[1].detach().numpy()[0]
            output = model(img)
            descriptorsVM.append(output)
            coordsVM.append(imgCoords)
    descriptorsVM = torch.squeeze(torch.stack(descriptorsVM)).to(device)
    treeCoordsVM = KDTree(coordsVM, leaf_size=2)
    model.train(True)
    return descriptorsVM, coordsVM, treeCoordsVM


def build_vm_lf(model_RGB, model_f, dataloader, device="cuda"):
    coordsVM, desc_RGB, desc_f = [], [], []
    model_RGB.eval()
    model_f.eval()
    with torch.no_grad():
        for _, vmData in enumerate(dataloader, 0):
            img_RGB, img_f, imgCoords = vmData[0].float().to(device), vmData[1].float().to(device), vmData[2].detach().numpy()[0]
            out_RGB, out_f = model_RGB(img_RGB), model_f(img_f) # .cpu().detach().numpy()[0]
            desc_RGB.append(out_RGB)
            desc_f.append(out_f)
            coordsVM.append(imgCoords)
    desc_RGB = torch.stack(desc_RGB).squeeze(1).to(device)
    desc_f = torch.stack(desc_f).squeeze(1).to(device)
    #para PCA
    #treeDescVM = KDTree(descriptorsVM, leaf_size=2)
    treeCoordsVM = KDTree(coordsVM, leaf_size=2)

    return desc_RGB, desc_f, coordsVM, treeCoordsVM


# create a new function in which you do the following:
# you perform the same test as in the previous function, but using only one feature per time
# you have to store, for each image, the indexes of the K retrieved images
# this function must have, among its parameters, the feature that you want to use and the value of K



def get_predictions(pkl_path, model, testDataloader, descriptorsVM, treeCoords, coordsVM, lf_method=None, env="FR_A", device="cuda"):

    d_threshold = get_distance_threshold(env)
    results_list = []

    with torch.no_grad():

        for i, data in enumerate(testDataloader, 0):

            if lf_method is not None:
                img_RGB, img_d, coordsImgTest = data[0].float().to(device), data[1].float().to(device), data[2].detach().numpy()[0]
                out_RGB, out_d = model[0](img_RGB), model[1](img_d)
                out, descVM = late_fusion(out_RGB, out_d, descriptorsVM[0], descriptorsVM[1], lf_method=lf_method)
            else:
                img_RGB, coordsImgTest = data[0].float().to(device), data[1].detach().numpy()[0]
                out = model(img_RGB)
                descVM = descriptorsVM

            idxDesc = torch.argsort(F.pairwise_distance(out, descVM), descending=False).cpu().numpy() #[0]

            _, idxGeom = treeCoords.query(coordsImgTest.reshape(1, -1), k=len(descVM))
            idxMinReal = idxGeom[0][0]

            n = int(np.floor(len(coordsVM)/100))
            for k in range(n):
                coordsPredictedImg = coordsVM[idxDesc[k]]
                errorDist = np.linalg.norm(coordsImgTest - coordsPredictedImg)
                if errorDist <= d_threshold:
                    break
                k += 1

            # Guardar información de esta imagen
            results_list.append({
                "query_index": i,
                "retrieved_indices": idxDesc[:n].tolist(),  # Top n recuperadas
                "real_index": int(idxMinReal),
                "correct_index": int(k) if k < n else -1,  # -1 si no encontró dentro de top-n
                "query_coords": coordsImgTest.tolist(),
                "real_coords": coordsVM[int(idxMinReal)].tolist(),
                "retrieved_coords": [coordsVM[idx].tolist() for idx in idxDesc[:n]]
            })

            # Guardar todos los resultados en UN SOLO archivo pickle
    with open(pkl_path, "wb") as f:
        pickle.dump(results_list, f)

    print(f"Results saved to {pkl_path}")


    return



def late_fusion(out_RGB, out_depth, descVM_RGB, descVM_depth, lf_method="concat"):
    if lf_method == "concat":
        out = torch.cat((out_RGB, out_depth), dim=-1)
        outDescriptorsVM = torch.cat((descVM_RGB, descVM_depth), dim=-1)
    elif lf_method == "sum":
        out = out_RGB + out_depth
        outDescriptorsVM = descVM_RGB + descVM_depth
    elif lf_method == "sum_prod":
        out = out_RGB + out_RGB * out_depth
        outDescriptorsVM = descVM_RGB + descVM_RGB * descVM_depth
    elif lf_method == "weighted_sum":
        out = 0.6*out_RGB + 0.4*out_depth
        outDescriptorsVM = 0.6*descVM_RGB + 0.4*descVM_depth

    elif lf_method == "confidence":
        
        dist_RGB = np.array(sorted(F.pairwise_distance(out_RGB, descVM_RGB).cpu().detach().numpy()))
        inv_dist_RGB = 1 / (dist_RGB + 1e-8)  
        conf_RGB = inv_dist_RGB[0]/sum(inv_dist_RGB)

        dist_d = np.array(sorted(F.pairwise_distance(out_depth, descVM_depth).cpu().detach().numpy()))
        inv_dist_d = 1 / (dist_d + 1e-8)  
        conf_d = inv_dist_d[0]/sum(inv_dist_d)

        outDescriptorsVM = conf_RGB/(conf_RGB + conf_d) * descVM_RGB + conf_d/(conf_RGB + conf_d) * descVM_depth
        out = conf_RGB/(conf_RGB + conf_d) * out_RGB + conf_d/(conf_RGB + conf_d) * out_depth
    return out, outDescriptorsVM





# quiero que crees una función en la que se comparen los resultados almacenados en los archivos .pkl entre el método de late fusion y el baseline
# tienes que calcular, para cada entorno y secuencia, el R@1, el R@1%, el número de veces que aciertan ambos métodos,
# el número de veces que acierta solo el método late fusion, el número de veces que acierta solo el baseline y el número de veces que fallan ambos métodos (usually just one point)
def compare_lf_baseline_results(env, ilum, k=1):
    
    # Cargar los resultados desde los archivos pickle
    with open(f"PKL_FILES/LF/{env}_{ilum}.pkl", "rb") as f:
        lf_results = pickle.load(f)

    with open(f"PKL_FILES/BASELINE/{env}_{ilum}.pkl", "rb") as f:
        baseline_results = pickle.load(f)

    assert len(lf_results) == len(baseline_results), "Los archivos .pkl deben tener el mismo número de entradas."

    both_correct = 0
    only_lf_correct = 0
    only_baseline_correct = 0
    both_incorrect = 0

    for lf_result, baseline_result in zip(lf_results, baseline_results):
        lf_correct_index = lf_result["correct_index"]
        baseline_correct_index = baseline_result["correct_index"]

        lf_correct = lf_correct_index != -1 and lf_correct_index < k
        baseline_correct = baseline_correct_index != -1 and baseline_correct_index < k

        if lf_correct and baseline_correct:
            both_correct += 1
            """
            if both_correct == 10 and env == "atrium" and ilum == "daytime1":
                query_path = get_img_path_from_index('360LOC', True, env, ilum, lf_result['query_index'])
                db_path = get_img_path_from_index('360LOC', False, env, ilum, lf_result['real_index'])
                retrieved_baseline_paths = get_img_path_from_index('360LOC', False, env, ilum, baseline_result['retrieved_indices'][0])
                retrieved_lf_paths = get_img_path_from_index('360LOC', False, env, ilum, lf_result['retrieved_indices'][0])
                print(f"Query: {query_path}, DB real: {db_path}, Ret. Baseline: {retrieved_baseline_paths}, Ret. LF: {retrieved_lf_paths}")
            """
        elif lf_correct and not baseline_correct:
            only_lf_correct += 1
            # de forma aleatoria, imprime el índice de la imagen y las coordenadas de la imagen query
            """
            if only_lf_correct % 10 == 0:
                query_path = get_img_path_from_index('360LOC', True, env, ilum, lf_result['query_index'])
                db_path = get_img_path_from_index('360LOC', False, env, ilum, lf_result['real_index'])
                retrieved_baseline_paths = get_img_path_from_index('360LOC', False, env, ilum, baseline_result['retrieved_indices'][0])
                retrieved_lf_paths = get_img_path_from_index('360LOC', False, env, ilum, lf_result['retrieved_indices'][0])
                print(f"Query: {query_path}, DB real: {db_path}, Ret. Baseline: {retrieved_baseline_paths}, Ret. LF: {retrieved_lf_paths}")
                #print(f"Imagen query (LF correcto): {lf_result['query_index']}, Imagen DB real: {lf_result['real_index']}, Retrieved Baseline: {baseline_result['retrieved_indices'][0]}, Retrieved LF: {lf_result['retrieved_indices'][0]}")
                """
        elif not lf_correct and baseline_correct:
            only_baseline_correct += 1
        else:
            both_incorrect += 1

        if not lf_correct:
            query_coords, retrieved_coords = lf_result['query_coords'], lf_result['retrieved_coords'][0]
            distance = np.linalg.norm(np.array(query_coords) - np.array(retrieved_coords))
            if distance > 80:
                query_path = get_img_path_from_index('360LOC', True, env, ilum, lf_result['query_index'])
                db_path = get_img_path_from_index('360LOC', False, env, ilum, lf_result['real_index'])
                retrieved_lf_paths = get_img_path_from_index('360LOC', False, env, ilum, lf_result['retrieved_indices'][0])
                #print(f"Query coords: {query_coords}, Retrieved coords: {retrieved_coords}")
                print(f"Query: {query_path}, DB real: {db_path}, Retrieved LF: {retrieved_lf_paths}, distance: {distance}m")

    return {
        "both_correct": both_correct,
        "only_lf_correct": only_lf_correct,
        "only_baseline_correct": only_baseline_correct,
        "both_incorrect": both_incorrect
    }










