from PIL import Image, ImageDraw, ImageFont
import imageio
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import os
import numpy as np
import pickle
from utils.functions import get_cond_ilum, get_img_path_from_index, get_distance_threshold
import csv
import cv2


def generate_gif(env, save_path="late_fusion.mp4", duration_per_frame=200, num_shown_frames=50):
    

    # Obtener todas las coordenadas del modelo visual (database) del CSV
    frames_data = []
    if "_" in env:
        csv_path = f"CSV/EXP1/VisualModel_{env}.csv"
        datasetDir = "/home/arvc/Marcos/INVESTIGACION/0_DATASETS/COLD"
    else:
        csv_path = f"CSV/EXP1_360LOC/database360_{env}_daytime{_360Loc_trainSeq[_360Loc_envs.index(env)]}.csv"
        datasetDir = "/home/arvc/Marcos/INVESTIGACION/0_DATASETS/360Loc"
        
    with open(csv_path, 'r') as f:
        reader = csv.reader(f)
        next(reader)  # Skip header
        rows = list(reader)
        num_samples = len(rows)
        random_samples = np.linspace(0, (num_samples-1), num_shown_frames, dtype=int)
        
        row_idx = 0
        for row in rows:
            if row_idx in random_samples:
                if "_" in env:
                    image_path = f"{datasetDir}/{env}/Train/" + row[0]
                    depth_path = f"{datasetDir}/DEPTH/vitl/GRAY/{env}/Train/" + row[0]
                else:
                    image_path = row[0].replace("image", "image_resized")
                    depth_path = image_path.replace("image_resized", "/vitl/GRAY")
                
                # Load panoramic image
                image = Image.open(image_path)
                image_array = np.array(image).astype(np.uint8)
                
                # Load raw depth
                raw_depth = Image.open(depth_path)
                raw_depth_array = np.array(raw_depth)
                if len(raw_depth_array.shape) == 3:
                    raw_depth_array = raw_depth_array[:,:,0]
                raw_depth_array = raw_depth_array.astype(np.uint8)
                
                # Preprocess depth
                preprocessed_depth = cv2.equalizeHist(raw_depth_array)
                preprocessed_depth = 255 - preprocessed_depth
                sharpening_kernel = np.array([[-1, -1, -1],
                                              [-1,  9, -1],
                                              [-1, -1, -1]])
                preprocessed_depth = cv2.filter2D(preprocessed_depth, -1, sharpening_kernel)
                preprocessed_depth = cv2.applyColorMap(preprocessed_depth, cv2.COLORMAP_HSV)
                
                frames_data.append({
                    'image': image_array,
                    'raw_depth': raw_depth_array,
                    'preprocessed_depth': preprocessed_depth
                })
            row_idx += 1
    
    images = []
    
    for frame_data in frames_data:
        # Both COLD and 360Loc: 2 rows - First row: panoramic + raw depth, Second row: preprocessed depth
        fig = plt.figure(figsize=(14.08, 10.56))
        
        # Row 1, Col 1: Panoramic Image
        ax1 = plt.subplot(2, 2, 1)
        ax1.imshow(frame_data['image'], cmap='gray')
        ax1.set_title('Panoramic Image', fontsize=28, fontweight='bold', pad=10)
        ax1.axis('off')
        
        # Row 1, Col 2: Raw Depth Map
        ax2 = plt.subplot(2, 2, 2)
        ax2.imshow(frame_data['raw_depth'], cmap='gray')
        ax2.set_title('Raw Depth Map', fontsize=28, fontweight='bold', pad=10)
        ax2.axis('off')
        
        # Row 2: Preprocessed Depth Map (spans both columns)
        ax3 = plt.subplot(2, 1, 2)
        ax3.imshow(frame_data['preprocessed_depth'])
        ax3.set_title('Preprocessed Depth Map', fontsize=32, fontweight='bold', pad=10)
        ax3.axis('off')
        
        plt.tight_layout()
        plt.savefig("temp_frame.png", dpi=100)
        plt.close()
        
        images.append(imageio.v2.imread("temp_frame.png"))

    # Crear el video MP4
    # fps = frames por segundo (1000ms / duration_per_frame)
    fps = 1000 / duration_per_frame
    imageio.mimsave(save_path, images, fps=fps, codec='libx264', quality=8)
    
    # Eliminar archivo temporal solo si existe
    if os.path.exists("temp_frame.png"):
        os.remove("temp_frame.png")
    
    print(f"Video guardado en {save_path} con {len(images)} frames")

    return

_360Loc_envs = ["atrium", "concourse", "hall", "piatrium"]
_360Loc_trainSeq = ["0", "1", "0", "2"]
_360Loc_condIlum = [["daytime1", "daytime2", "nighttime1", "nighttime2"],
                     ["daytime0", "daytime2", "nighttime0"],
                     ["daytime1", "daytime2", "nighttime1", "nighttime2"],
                    ["daytime0", "daytime1", "nighttime0"]]

envs = ["FR_A", "FR_B", "SA_A", "SA_B"]


if __name__ == "__main__":
    env = "atrium"
    generate_gif(env, save_path=f"FIGURAS/DEPTH_VIDEOS/360loc.mp4",
                    duration_per_frame=200, num_shown_frames=50)

    env = "FR_A"
    generate_gif(env, save_path=f"FIGURAS/DEPTH_VIDEOS/cold.mp4",
                    duration_per_frame=200, num_shown_frames=50)
