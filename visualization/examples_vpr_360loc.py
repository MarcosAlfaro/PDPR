from PIL import Image, ImageDraw, ImageFont
import imageio
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import os
import numpy as np
import pickle
from utils.functions import get_cond_ilum, get_img_path_from_index, get_distance_threshold, get_idx_from_image_path
import csv

def load_late_fusion_results(env, ilum):
    with open(f"PKL_FILES/LF/{env}_{ilum}.pkl", "rb") as f:
            lf_results = pickle.load(f)
    return lf_results


def generate_frame(env, ilum, query, lf_results, save_path="late_fusion.png"):
    
    
    d_threshold = get_distance_threshold(env)
    num_samples = len(lf_results)
    query_idxs = [lf_results[i]['query_index'] for i in range(num_samples)]
    gt_idxs = [lf_results[i]['real_index'] for i in range(num_samples)]
    retrieved_idxs = [lf_results[i]['retrieved_indices'] for i in range(num_samples)]

    # Obtener todas las coordenadas del modelo visual (database) del CSV
    db_coords_list = []
    if "_" in env:
        csv_path = f"CSV/EXP1/VisualModel_{env}.csv"
    else:
        csv_path = f"CSV/EXP1_360LOC/database360_{env}_daytime{_360Loc_trainSeq[_360Loc_envs.index(env)]}.csv"
    with open(csv_path, 'r') as f:
        reader = csv.reader(f)
        next(reader)  # Skip header
        for row in reader:
            x, y = float(row[1]), float(row[2])
            db_coords_list.append([x, y])
    
    all_db_coords = np.array(db_coords_list)
    n = int(np.floor(len(all_db_coords)/100))
    
    # Calcular límites fijos para el mapa (con un pequeño margen)
    x_min, x_max = all_db_coords[:, 0].min(), all_db_coords[:, 0].max()
    y_min, y_max = all_db_coords[:, 1].min(), all_db_coords[:, 1].max()
    margin_x = (x_max - x_min) * 0.05
    margin_y = (y_max - y_min) * 0.05

    i = get_idx_from_image_path("360LOC", True, env, ilum, query)
    
    # Verificar que se encontró el índice
    if i is None:
        #print(f"Error: No se pudo encontrar la imagen query en los resultados")
        #print(f"Query path: {query}")
        #print(f"Número de muestras en lf_results: {num_samples}")
        # Intentar buscar manualmente en query_idxs
        for idx, q_idx in enumerate(query_idxs):
            q_path = get_img_path_from_index("360LOC", True, env, ilum, q_idx)
            if q_path == query:
                i = idx
                #print(f"Encontrado manualmente en índice: {i}")
                break
        if i is None:
            raise ValueError(f"No se puede encontrar la imagen query: {query}")
    
    if "_" in env:
        db = "COLD"
    else:
        db = "360LOC"
    query_path = query
    gt_path = get_img_path_from_index(db, False, env, ilum, gt_idxs[i])
    retrieved_path = get_img_path_from_index(db, False, env, ilum, retrieved_idxs[i][0])
    query_coords = lf_results[i]['query_coords']
    gt_coords = lf_results[i]['real_coords']
    

    test_img, real_img, predicted_img = Image.open(query_path), Image.open(gt_path), Image.open(retrieved_path)


    # Calcular la distancia entre las coordenadas
    retrieved_coords_graph = lf_results[i]['retrieved_coords'][0]
    k = -1
    for j in range(n+1):
        retrieved_coords = lf_results[i]['retrieved_coords'][j]
        dist = np.linalg.norm(np.array(query_coords) - np.array(retrieved_coords))
        if dist < d_threshold:
            k = j
            break
    
    # Si no se encontró ninguna imagen dentro del umbral, k = -1
    if k == -1:
        # Usar la primera imagen recuperada para mostrar
        retrieved_coords = lf_results[i]['retrieved_coords'][0]
        border_color = "#ff0000"  # Rojo si no es acierto
    elif k == 0:
        border_color = "#008f00"  # Verde si es acierto de R@1
    elif k <= n:
        border_color = "#ffa600"  # Naranja si es acierto de R@(n+1)
    else:
        border_color = "#ff0000"  # Rojo si no es acierto de R@1%

    # Dibujar el borde en la imagen predicha
    draw = ImageDraw.Draw(predicted_img)
    border_width = 10
    draw.rectangle([(0, 0), (predicted_img.width - 1, predicted_img.height - 1)], outline=border_color,
                    width=border_width)

    # Cargar mapas de profundidad para 360Loc
    query_depth_path = query_path.replace("image_resized", "vitl/GRAY")
    gt_depth_path = gt_path.replace("image_resized", "vitl/GRAY")
    retrieved_depth_path = retrieved_path.replace("image_resized", "vitl/GRAY")

    query_depth = Image.open(query_depth_path)
    gt_depth = Image.open(gt_depth_path)
    retrieved_depth = Image.open(retrieved_depth_path)
    
    # Crear figura con matplotlib (3x3 grid)
    # figsize ajustado para 360Loc: imágenes con proporción 1:2 (más altas que COLD)
    # Aumentamos la altura para acomodar las imágenes más altas
    fig = plt.figure(figsize=(14, 14.5))
    
    # Título principal (y controla la posición vertical: valores más bajos = más cerca de las ventanas)
    fig.suptitle(f'Correct retrieval', fontsize=48, fontweight='bold', y=0.98)
    # Subtítulo centrado debajo del título principal
    fig.text(0.5, 0.91, f"{env}, Query: {ilum}, Database: daytime{_360Loc_trainSeq[_360Loc_envs.index(env)]}", 
             fontsize=28, ha='center')

    # Usar GridSpec para controlar los tamaños de las filas
    # Para 360Loc: proporción 1:2, imágenes más altas que COLD
    from matplotlib.gridspec import GridSpec
    gs = GridSpec(3, 3, figure=fig, height_ratios=[0.6, 0.6, 1.4], hspace=0, wspace=0.02)
    
    # Fila 1, Col 1: Query RGB Image
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(test_img)
    ax1.set_title('Query', fontsize=30)
    ax1.axis('off')
    
    # Fila 1, Col 2: Ground Truth RGB Image
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.imshow(real_img)
    ax2.set_title('Ground Truth', fontsize=30)
    ax2.axis('off')
    
    # Fila 1, Col 3: Retrieved RGB Image
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.imshow(predicted_img)
    ax3.set_title('Retrieved', fontsize=30)
    ax3.axis('off')
    
    # Fila 2, Col 1: Query Depth Map
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.imshow(query_depth, cmap='gray')
    ax4.set_title('Query Depth', fontsize=26)
    ax4.axis('off')
    
    # Fila 2, Col 2: Ground Truth Depth Map
    ax5 = fig.add_subplot(gs[1, 1])
    ax5.imshow(gt_depth, cmap='gray')
    ax5.set_title('Ground Truth Depth', fontsize=26)
    ax5.axis('off')
    
    # Fila 2, Col 3: Retrieved Depth Map
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.imshow(retrieved_depth, cmap='gray')
    ax6.set_title('Retrieved Depth', fontsize=26)
    ax6.axis('off')
    
    # Fila 3: Mapa de posiciones (ocupa toda la fila)
    ax7 = fig.add_subplot(gs[2, :])

    # Plotear todas las posiciones de la base de datos
    ax7.scatter(all_db_coords[:, 0], all_db_coords[:, 1], 
                c='blue', s=15, alpha=0.5, label='Database Positions', marker='.')
    
    # Posición de la query (cruz roja)
    ax7.plot(query_coords[0], query_coords[1], 'rx', markersize=20, 
            markeredgewidth=3, label='Query Position')
    
    # Posición de la imagen recuperada (punto naranja)
    ax7.plot(retrieved_coords_graph[0], retrieved_coords_graph[1], 'o', 
            color='orange', markersize=15, markeredgewidth=2, 
            markerfacecolor='orange', label='Retrieved Database Position')
    
    # Posición del ground truth (anillo verde)
    ax7.plot(gt_coords[0], gt_coords[1], 'o', 
            color='green', markersize=18, markeredgewidth=3, 
            markerfacecolor='none', label='Nearest Database Position')
    
    ax7.set_title('Positions on Map', fontsize=26, fontweight='bold')
    ax7.set_xlabel('x (m)', fontsize=20)
    ax7.set_ylabel('y (m)', fontsize=20)
    ax7.grid(True, alpha=0.3)
    ax7.legend(loc='best', fontsize=14)
    
    # Calcular la proporción basada en los datos reales
    data_width = x_max - x_min
    data_height = y_max - y_min
    #aspect_ratio = data_width / data_height if data_height > 0 else 1.5
    
    # Fijar límites de los ejes
    #ax4.set_xlim(x_min - margin_x, x_max + margin_x)
    #ax4.set_ylim(y_min - margin_y, y_max + margin_y)
    #ax4.set_aspect(1.2, adjustable='box')
    
    # rect=[left, bottom, right, top] ajusta el espacio para el suptitle
    # No usar tight_layout con GridSpec ya que ya tiene hspace y wspace configurados
    plt.subplots_adjust(top=0.90, bottom=0.05)
    # Guardar con tamaño fijo para que todos los frames tengan el mismo tamaño
    plt.savefig(save_path, dpi=100)
    plt.close()

    return

_360Loc_envs = ["atrium", "concourse", "hall", "piatrium"]
_360Loc_trainSeq = ["0", "1", "0", "2"]
_360Loc_condIlum = [["daytime1", "daytime2", "nighttime1", "nighttime2"],
                     ["daytime0", "daytime2", "nighttime0"],
                     ["daytime1", "daytime2", "nighttime1", "nighttime2"],
                    ["daytime0", "daytime1", "nighttime0"]]

envs = ["FR_A", "FR_B", "SA_A", "SA_B"]


if __name__ == "__main__":
    env = "hall"
    ilum = "nighttime2"
    query = "/home/arvc/Marcos/INVESTIGACION/0_DATASETS/360LOC/hall/query_360/nighttime_360_2/image_resized/0107.jpg"
    lf_results = load_late_fusion_results(env, ilum)
    generate_frame(env, ilum, query, lf_results, save_path=f"FIGURAS/FRAMES/{env}_{ilum}_correct.png")


