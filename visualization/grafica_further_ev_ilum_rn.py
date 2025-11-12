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
environments = ['FR-A', 'FR-B', 'SA-A', 'SA-B', 'Avg.']
y_limits = (83, 101) # Límites del eje Y solicitados (default)

# --- Datos "Cloudy" ---
data_cloudy = {
    'Baseline': [98.50, 90.99, 95.12, 98.92, 95.88],
    'Ours':       [98.19, 92.08, 94.77, 99.16, 96.05]
}
df_cloudy = pd.DataFrame(data_cloudy, index=environments)

# --- Datos "Night" ---
data_night = {
    'Baseline': [99.19, np.nan, 84.83, 90.69, 91.57],
    'Ours':       [99.30, np.nan, 90.30, 92.41, 94.00]
}
df_night = pd.DataFrame(data_night, index=environments)

# --- Datos "Sunny" ---
data_sunny = {
    'Baseline': [95.27, 96.16, np.nan, 98.85, 96.76],
    'Ours':       [97.54, 95.88, np.nan, 99.54, 97.65]
}
df_sunny = pd.DataFrame(data_sunny, index=environments)

# --- MODIFICACIÓN: Renombrar columnas según solicitado ---
df_cloudy = df_cloudy.rename(columns={'Baseline': 'RGB', 'Ours': 'Fusion (Ours)'})
df_night = df_night.rename(columns={'Baseline': 'RGB', 'Ours': 'Fusion (Ours)'})
df_sunny = df_sunny.rename(columns={'Baseline': 'RGB', 'Ours': 'Fusion (Ours)'})


# ------------------------------------------------------------------
# Función modificada para crear y GUARDAR gráficas de BARRAS
# ------------------------------------------------------------------
def create_bar_plot(df, title, filename, y_limits=y_limits, metric='R@1% (%)'): # Y-label from script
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
    df_bars.plot(
        kind='bar',        # Tipo: barras
        ax=ax,             # Especificar los ejes a usar
        rot=0,             # Pone las etiquetas del eje X horizontales
        zorder=3,          # Dibuja las barras delante de la rejilla
        color=[color_rgb_bar, color_fusion_bar] # Colores claros
    )
    
    # --- 4. Configuración de etiquetas y títulos ---
    ax.set_title(title, fontsize=28, weight='bold')
    ax.set_xlabel('Environment', fontsize=26)
    ax.set_ylabel(metric, fontsize=26) # Usar el parámetro 'metric'
    
    # --- 5. Configuración de límites y rejilla ---
    ax.set_ylim(y_limits)
    # Pone la rejilla detrás de las barras (zorder=0)
    ax.grid(True, linestyle='--', alpha=0.7, zorder=0) 

    TICK_FONTSIZE = 20
    ax.tick_params(axis='x', labelsize=TICK_FONTSIZE)
    ax.tick_params(axis='y', labelsize=TICK_FONTSIZE)
    
    # --- 6. Añadir líneas de promedio ---
    if avg_values is not None:
        # Iterar sobre las columnas ('RGB', 'Fusion (Ours)') y sus promedios
        for col_name, avg_val in avg_values.items():
            if col_name in line_colors and pd.notna(avg_val): # Chequear por nans
                ax.axhline(
                    y=avg_val,
                    color=line_colors[col_name], # Asigna color oscuro
                    linestyle='--',      # Línea discontinua
                    linewidth=2.5,       # Grosor de la línea
                    label=f'{col_name} (Avg.)', # Añadir etiqueta
                    zorder=5             # Dibuja la línea por delante de todo
                )
                
    # --- 7. Configuración de la leyenda ---
    # MODIFICADO: Añadido loc='lower left', fontsize=24
    ax.legend(fontsize=20, loc='lower right')
            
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
# Generar y guardar las tres gráficas
# ------------------------------------------------------------------

print("Iniciando la generación de gráficas...")

# 1. Gráfica para "Cloudy"
create_bar_plot(
    df_cloudy, 
    'Performance in Cloudy (R@1%)', 
    'performance_Rn_cloudy.png',
    (89.8, 100.2),
    'R@1% (%)' # Se pasa el Y-label
)
"""
# 2. Gráfica para "Night"
create_bar_plot(
    df_night, 
    'Performance in Night (R@1%)', 
    'performance_Rn_night.png',
    (83.8, 100.2),
    'R@1% (%)' # Se pasa el Y-label
)"""

# 3. Gráfica para "Sunny"
create_bar_plot(
    df_sunny, 
    'Performance in Sunny (R@1%)', 
    'performance_Rn_sunny.png',
    (89.8, 100.2),
    'R@1% (%)' # Se pasa el Y-label
)

print("\nProceso completado. Las 3 gráficas han sido guardadas como archivos .png.")