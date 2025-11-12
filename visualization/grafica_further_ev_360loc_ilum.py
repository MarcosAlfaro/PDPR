import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

# ------------------------------------------------------------------
# Configuración de estilo (mismo tamaño de fuente)
# ------------------------------------------------------------------
plt.rcParams.update({
    'font.size': 18,        
    'axes.titlesize': 18,     
    'axes.labelsize': 24,     
    'xtick.labelsize': 18,    
    'ytick.labelsize': 18,    
    'legend.fontsize': 18,    
    'figure.titlesize': 28    
})

# ------------------------------------------------------------------
# Definición de los datos
# ------------------------------------------------------------------
environments = ['day', 'night', 'Avg.']

# --- Datos "R1" ---
data_r1 = {
    'Baseline': [86.57, 66.32, 76.44],
    'Ours':       [84.56, 70.83, 77.70]
}
df_r1 = pd.DataFrame(data_r1, index=environments)

# --- Datos "R1%" ---
data_rn = {
    'Baseline': [92.71, 77.71, 85.21],
    'Ours':       [92.88, 82.26, 87.57]
}
df_rn = pd.DataFrame(data_rn, index=environments)

# --- MODIFICACIÓN: Renombrar columnas según solicitado ---
df_r1 = df_r1.rename(columns={'Baseline': 'RGB', 'Ours': 'Fusion (Ours)'})
df_rn = df_rn.rename(columns={'Baseline': 'RGB', 'Ours': 'Fusion (Ours)'})


# ------------------------------------------------------------------
# Función modificada para crear y GUARDAR gráficas de BARRAS
# ------------------------------------------------------------------
def create_bar_plot(df, title, filename, y_limits, metric='R@1 (%)'):
    """
    Genera una gráfica de BARRAS a partir de un DataFrame y la guarda
    en un archivo, con líneas de promedio.
    """
    
    # --- Extraer valores de Avg. ---
    avg_rgb = df.loc['Avg.', 'RGB']
    avg_fusion = df.loc['Avg.', 'Fusion (Ours)']
    
    # --- DataFrame solo para barras (day, night) ---
    df_bars = df.loc[['day', 'night']]
    
    # --- Definir colores (barras claras, líneas oscuras) ---
    color_rgb_bar = '#aec7e8'     # Azul claro
    color_fusion_bar = '#ffbb78'  # Naranja claro
    color_rgb_line = '#1f77b4'    # Azul estándar (más oscuro)
    color_fusion_line = '#ff7f0e' # Naranja estándar (más oscuro)
    
    # Crear la figura y los ejes
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # --- Generar la gráfica de BARRAS ---
    df_bars.plot(
        kind='bar',         # Tipo de gráfica: barras
        ax=ax,              # Especificar los ejes
        color=[color_rgb_bar, color_fusion_bar], # Colores claros para barras
        rot=0               # Etiquetas del eje X horizontales
    )
    
    # --- Añadir líneas de promedio ---
    ax.axhline(
        y=avg_rgb, 
        color=color_rgb_line, 
        linestyle='--',         # Estilo de línea: dashed
        linewidth=2.5, 
        label='RGB (Avg.)'      # Etiqueta para la leyenda
    )
    ax.axhline(
        y=avg_fusion, 
        color=color_fusion_line, 
        linestyle='--',         # Estilo de línea: dashed
        linewidth=2.5, 
        label='Fusion (Ours) (Avg.)' # Etiqueta para la leyenda
    )
    
    # --- Configuración de etiquetas y títulos (en inglés) ---
    ax.set_title(title, fontsize=28, weight='bold')
    ax.set_xlabel('Environment', fontsize=26)
    ax.set_ylabel(metric, fontsize=26)
    
    # --- Configuración de límites y rejilla (solicitados) ---
    ax.set_ylim(y_limits)
    ax.grid(True, linestyle='--', alpha=0.7) # Activa la rejilla

    TICK_FONTSIZE = 20
    ax.tick_params(axis='x', labelsize=TICK_FONTSIZE)
    ax.tick_params(axis='y', labelsize=TICK_FONTSIZE)
    
    # --- Configuración de la leyenda ---
    handles, labels = ax.get_legend_handles_labels()
    
    # El plot de barras genera etiquetas 'RGB' y 'Fusion (Ours)'
    # Las líneas axhline generan 'RGB (Avg.)' y 'Fusion (Ours) (Avg.)'
    # Las mostramos todas en la ubicación solicitada.
    ax.legend(
        handles=handles, 
        labels=labels, 
        fontsize=24, 
        loc='lower left' # Ubicación: bottom left
    )
            
    plt.tight_layout() # Ajusta la gráfica
    
    # --- Guardar la figura en vez de mostrarla ---
    try:
        # Usar nuevos nombres de archivo para las gráficas de barras
        bar_filename = filename.replace('.png', '_bars.png')
        plt.savefig(bar_filename, bbox_inches='tight', dpi=150)
        print(f"Gráfica guardada exitosamente como: {bar_filename}")
    except Exception as e:
        print(f"Error al guardar la gráfica {bar_filename}: {e}")
    
    # Cerrar la figura para liberar memoria
    plt.close(fig)

# ------------------------------------------------------------------
# Generar y guardar las gráficas de barras
# ------------------------------------------------------------------

print("Iniciando la generación de gráficas de barras...")

# 1. Gráfica para "R1"
create_bar_plot( 
    df_r1, 
    'Performance under day/night (R@1)', 
    'performance_R1_ilum.png', # Nombre base, se añadirá '_bars.png'
    (64.8, 87.7),
    'R@1 (%)'
)

# 2. Gráfica para "R1%"
create_bar_plot( 
    df_rn, 
    'Performance under day/night (R@1%)', 
    'performance_Rn_ilum.png', # Nombre base, se añadirá '_bars.png'
    (74.8, 95.2),
    'R@1% (%)'
)

print("\nProceso completado. Las gráficas han sido guardadas como archivos .png.")