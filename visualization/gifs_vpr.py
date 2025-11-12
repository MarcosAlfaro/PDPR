from PIL import Image, ImageDraw, ImageFont
import imageio
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import os
import numpy as np
import pickle
from utils.functions import get_cond_ilum, get_img_path_from_index, get_distance_threshold
import csv

def load_late_fusion_results(env, ilum):
    with open(f"PKL_FILES/LF/{env}_{ilum}.pkl", "rb") as f:
            lf_results = pickle.load(f)
    return lf_results


def generate_gif(env, ilum, lf_results, save_path="late_fusion.mp4", duration_per_frame=1000, num_shown_frames=10):
    
    
    d_threshold = get_distance_threshold(env)
    num_samples = len(lf_results)
    random_samples, idx_random_sample = np.linspace(0, num_samples-1, num_shown_frames, dtype=int), 0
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
    
    images = []
    
    for i in range(num_samples):
        if i not in random_samples:
            continue
        idx_random_sample += 1
        if "_" in env:
            db = "COLD"
        else:
            db = "360LOC"
        query_path = get_img_path_from_index(db, True, env, ilum, query_idxs[i])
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

        # Crear figura con matplotlib (2x2 grid)
        # figsize ajustado para que dpi=100 genere dimensiones divisibles por 16
        # 14.08 x 10.08 inches * 100 dpi = 1408 x 1008 pixels (divisible por 16)
        fig = plt.figure(figsize=(14.08, 10.08))
        
        # Título principal (y controla la posición vertical: valores más bajos = más cerca de las ventanas)
        fig.suptitle(f'Query vs Database (Example {idx_random_sample}/{num_shown_frames})', 
                     fontsize=48, fontweight='bold', y=0.98)
        
        # 1. Query Image (superior izquierda)
        ax1 = plt.subplot(2, 2, 1)
        ax1.imshow(test_img)
        ax1.set_title('Query', fontsize=36)
        ax1.axis('off')
        
        # 2. Retrieved Image (superior derecha)
        ax2 = plt.subplot(2, 2, 2)
        ax2.imshow(predicted_img)
        ax2.set_title('Retrieved', fontsize=36)
        ax2.axis('off')
        
        # 3. Ground Truth Image (inferior izquierda)
        ax3 = plt.subplot(2, 2, 3)
        ax3.imshow(real_img)
        ax3.set_title('Ground Truth', fontsize=36)
        ax3.axis('off')
        
        # 4. Mapa de posiciones (inferior derecha)
        ax4 = plt.subplot(2, 2, 4)

        # Plotear todas las posiciones de la base de datos
        ax4.scatter(all_db_coords[:, 0], all_db_coords[:, 1], 
                   c='blue', s=10, alpha=0.5, label='Database Positions', marker='.')
        
        # Posición de la query (cruz roja)
        ax4.plot(query_coords[0], query_coords[1], 'rx', markersize=15, 
                markeredgewidth=3, label='Query Position')
        
        # Posición de la imagen recuperada (punto naranja)
        ax4.plot(retrieved_coords_graph[0], retrieved_coords_graph[1], 'o', 
                color='orange', markersize=12, markeredgewidth=2, 
                markerfacecolor='orange', label='Retrieved Database Position')
        
        # Posición del ground truth (anillo verde)
        ax4.plot(gt_coords[0], gt_coords[1], 'o', 
                color='green', markersize=15, markeredgewidth=3, 
                markerfacecolor='none', label='Nearest Database Position')
        
        ax4.set_title('Positions on Map', fontsize=22)
        ax4.set_xlabel('x (m)', fontsize=18)
        ax4.set_ylabel('y (m)', fontsize=18)
        ax4.grid(True, alpha=0.3)
        ax4.legend(loc='best', fontsize=11)
        
        # Calcular la proporción basada en los datos reales
        data_width = x_max - x_min
        data_height = y_max - y_min
        #aspect_ratio = data_width / data_height if data_height > 0 else 1.5
        
        # Fijar límites de los ejes
        #ax4.set_xlim(x_min - margin_x, x_max + margin_x)
        #ax4.set_ylim(y_min - margin_y, y_max + margin_y)
        #ax4.set_aspect(1.2, adjustable='box')
        
        # rect=[left, bottom, right, top] ajusta el espacio para el suptitle
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        # Guardar con tamaño fijo para que todos los frames tengan el mismo tamaño
        plt.savefig("temp_frame.png", dpi=100)
        plt.close()
        
        images.append(imageio.v2.imread("temp_frame.png"))

    # Crear el video MP4
    # fps = frames por segundo (1000ms / duration_per_frame)
    fps = 1000 / duration_per_frame
    imageio.mimsave(save_path, images, fps=fps, codec='libx264', quality=8)
    os.remove("temp_frame.png")  # Eliminar archivo temporal
    print(f"Video guardado en {save_path}")

    return

_360Loc_envs = ["atrium", "concourse", "hall", "piatrium"]
_360Loc_trainSeq = ["0", "1", "0", "2"]
_360Loc_condIlum = [["daytime1", "daytime2", "nighttime1", "nighttime2"],
                     ["daytime0", "daytime2", "nighttime0"],
                     ["daytime1", "daytime2", "nighttime1", "nighttime2"],
                    ["daytime0", "daytime1", "nighttime0"]]

envs = ["FR_A", "FR_B", "SA_A", "SA_B"]


if __name__ == "__main__":
    for env in _360Loc_envs:
        for ilum in _360Loc_condIlum[_360Loc_envs.index(env)]:
            lf_results = load_late_fusion_results(env, ilum)
            generate_gif(env, ilum, lf_results, save_path=f"FIGURAS/GIFS/{env}_{ilum}.mp4",
                         duration_per_frame=1000, num_shown_frames=20)
    
    for env in envs:
        condIlum = get_cond_ilum(env)
        for ilum in condIlum:
            lf_results = load_late_fusion_results(env, ilum)
            generate_gif(env, ilum, lf_results, save_path=f"FIGURAS/GIFS/{env}_{ilum}.mp4",
                         duration_per_frame=1000, num_shown_frames=20)
