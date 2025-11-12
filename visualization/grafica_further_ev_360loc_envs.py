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
    'legend.fontsize': 14,    
    'figure.titlesize': 28    
})

# ------------------------------------------------------------------
# Definición de los datos (MODIFICADO)
# ------------------------------------------------------------------
environments = ['atrium', 'concourse', 'hall', 'piatrium', 'Avg.']
# NOTA: Los límites Y originales se mantienen para las llamadas
y_limits_r1 = (59.8, 90.2)
y_limits_rn = (70.8, 95.2)

# --- Datos "R1" ---
# MODIFICADO: "Baseline" -> "RGB", "Ours" -> "Fusion (Ours)"
data_r1 = {
    'RGB': [74.88, 89.32, 80.71, 60.86, 76.44],
    'Fusion (Ours)': [78.81, 83.91, 83.01, 65.06, 77.70]
}
df_r1 = pd.DataFrame(data_r1, index=environments)

# --- Datos "R1%" ---
# MODIFICADO: "Baseline" -> "RGB", "Ours" -> "Fusion (Ours)"
data_rn = {
    'RGB': [86.05, 94.06, 89.36, 71.37, 85.21],
    'Fusion (Ours)': [90.49, 91.12, 93.21, 75.48, 87.57]
}
df_rn = pd.DataFrame(data_rn, index=environments)

# ------------------------------------------------------------------
# Función modificada para crear y GUARDAR gráficas de BARRAS
# ------------------------------------------------------------------
def create_bar_plot(df, title, filename, y_limits, metric='R@1 (%)'):
    """
    Genera una gráfica de BARRAS a partir de un DataFrame y la guarda
    en un archivo, incluyendo líneas de promedio horizontales.
    """
    
    # --- 1. Separar datos de barras y datos de promedio ---
    try:
        # Extraer los valores de promedio
        avg_values = df.loc['Avg.']
        # Crear un DataFrame solo con los entornos para las barras
        df_bars = df.drop('Avg.')
    except KeyError:
        print(f"Advertencia en '{title}': No se encontró la fila 'Avg.'.")
        avg_values = None
        df_bars = df

    # --- 2. Crear la figura y los ejes ---
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # --- 2b. Definir colores (barras claras, líneas oscuras) ---
    color_rgb_bar = '#aec7e8'     # Azul claro
    color_fusion_bar = '#ffbb78'  # Naranja claro
    color_rgb_line = '#1f77b4'    # Azul estándar (más oscuro)
    color_fusion_line = '#ff7f0e' # Naranja estándar (más oscuro)
    
    # Mapear nombres de columna a colores de LÍNEA
    line_colors = {
        'RGB': color_rgb_line,
        'Fusion (Ours)': color_fusion_line
    }
    
    # --- 3. Generar la gráfica de BARRAS ---
    # MODIFICADO: Se usan colores claros explícitos, se quita alpha
    df_bars.plot(
        kind='bar',        # CAMBIO: 'line' a 'bar'
        ax=ax,             # Especificar los ejes a usar
        rot=0,             # Pone las etiquetas del eje X horizontales
        zorder=3,          # Dibuja las barras delante de la rejilla
        color=[color_rgb_bar, color_fusion_bar] # MODIFICADO
    )
    
    # --- 4. Configuración de etiquetas y títulos ---
    ax.set_title(title, fontsize=28, weight='bold')
    ax.set_xlabel('Environment', fontsize=26)
    ax.set_ylabel(metric, fontsize=26)
    
    # --- 5. Configuración de límites y rejilla ---
    ax.set_ylim(y_limits)
    # Pone la rejilla detrás de las barras (zorder=0)
    ax.grid(True, linestyle='--', alpha=0.7, zorder=0) 

    TICK_FONTSIZE = 20
    ax.tick_params(axis='x', labelsize=TICK_FONTSIZE)
    ax.tick_params(axis='y', labelsize=TICK_FONTSIZE)
    
    # --- 6. Añadir líneas de promedio (MODIFICADO) ---
    if avg_values is not None:
        # Iterar sobre las columnas ('RGB', 'Fusion (Ours)') y sus promedios
        for col_name, avg_val in avg_values.items():
            if col_name in line_colors: # Asegurarse que tenemos color
                ax.axhline(
                    y=avg_val,
                    color=line_colors[col_name], # MODIFICADO: Asigna color oscuro
                    linestyle='--',      # Línea discontinua
                    linewidth=2.5,       # Grosor de la línea
                    label=f'{col_name} (Avg.)', # MODIFICADO: Añadir etiqueta
                    zorder=5             # Dibuja la línea por delante de todo
                )
                
    # --- 7. Configuración de la leyenda ---
    # MODIFICADO: Añadido loc='lower left'
    ax.legend(fontsize=20, loc='lower left')
            
    plt.tight_layout() # Ajusta la gráfica
    
    # --- 8. Guardar la figura ---
    try:
        plt.savefig(filename, bbox_inches='tight', dpi=150)
        print(f"Gráfica guardada exitosamente como: {filename}")
    except Exception as e:
        print(f"Error al guardar la gráfica {filename}: {e}")
    
    # Cerrar la figura para liberar memoria
    plt.close(fig)

# ------------------------------------------------------------------
# Generar y guardar las tres gráficas de BARRAS
# ------------------------------------------------------------------

print("Iniciando la generación de gráficas de BARRAS...")

# 1. Gráfica para "R1"
create_bar_plot(
    df_r1, 
    'Performance across Environments (R@1)', 
    'performance_R1_envs.png', # Nuevo nombre de archivo
    y_limits_r1,
    'R@1 (%)'
)

# 2. Gráfica para "R1%"
create_bar_plot(
    df_rn, 
    'Performance across Environments (R@1%)', 
    'performance_Rn_envs.png', # Nuevo nombre de archivo
    y_limits_rn,
    'R@1% (%)'
)