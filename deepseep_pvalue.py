# -*- coding: utf-8 -*-
"""
Created on Tue Jun 10 22:14:22 2025

@author: madai
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import pearsonr, spearmanr
import matplotlib.ticker as ticker
from matplotlib.offsetbox import AnchoredText
import re
import os  # Importamos os para manejo de directorios
from itertools import combinations
from matplotlib.lines import Line2D


# ====================
# LECTURA DE DATOS
# ====================
df_promedios = pd.DataFrame()
mgII = pd.read_csv('/Users/madai/OneDrive/Documentos/tesis_maestria/mgII.txt', delim_whitespace=True)
logmgII = pd.read_csv('/Users/madai/OneDrive/Documentos/tesis_maestria/logMgII.txt', delim_whitespace=True)
df_FWHMinst = pd.read_csv('/Users/madai/OneDrive/Documentos/tesis_maestria/mgii_dist.txt', delim_whitespace=True)

# Filtrado ajuste 2 gaussianas
mgII_2gaus = pd.read_csv('/Users/madai/OneDrive/Documentos/tesis_maestria/mgII_2gaus.txt', delim_whitespace=True)
logmgII_2gaus = pd.read_csv('/Users/madai/OneDrive/Documentos/tesis_maestria/logMgII_2gaus.txt', delim_whitespace=True)


# Etiquetas LaTeX
etiquetas_latex = {
    'log_Ll': r'$Log (L_{\mathrm{MgII}}$ [erg s$^{-1}$])',
    'logFWHM_vel': r'$Log (\mathrm{FWHM}_{\mathrm{MgII}}$ [km/s])',
    'log_Lc': r'$Log (\lambda L_{\lambda3000\AA}$ [erg s$^{-1}$])',
    'logCI': r'$Log (\mathrm{CI}_{\mathrm{MgII}})$',
    'logNTD': r'$Log$ (NTD)',
    'log_EW': r'$Log(\mathrm{EW}_{\mathrm{Mg\,II}} [\AA])$',
    'logMBH': r'$Log(M_{\mathrm{BH}}$ [$M_\odot$])',
    'logEddRate': r'$Log\,( \lambda_{\mathrm{Edd}})$',
    'logLbol': r'$Log (L_{Bol}$ [erg s$^{-1}$])',
    'LogJP2': r'$Log(Q_{Jet})$ [erg s$^{-1}$]'}

# Diccionario de pesos para orden de ejes
pesos = {
    'log_Lc': 12,
    'log_Ll': 11,
    'logLbol': 13,
    'logFWHM_vel': 9,
    'log_EW': 8,
    'logMBH': 15,
    'logEddRate': 14,
    'logNTD': 4,
    'LogJP2': 10 }
# ====================
# FILTRADO DE DATOS
# ====================
## Filtrando por clase ##
df_confirmed = logmgII[logmgII['Class'] == 'Confirmed-Blazar']
df_confirmed_lin = mgII[mgII['Class'] == 'Confirmed-Blazar']
df_possible = logmgII[logmgII['Class'] == 'Possible-Blazar']
df_possible_lin = mgII[mgII['Class'] == 'Possible-Blazar']
df_non = logmgII[logmgII['Class'] == 'Non-Blazar']
df_non_lin = mgII[mgII['Class'] == 'Non-Blazar']

## Filtrando por NTD (Confirmed) ##
conf_NTD2 = df_confirmed[df_confirmed['NTD']>=2]
conf_NTD2_lin = df_confirmed_lin[df_confirmed_lin['NTD']>=2]
conf_NTD12 = df_confirmed[(df_confirmed['NTD']>=1) & (df_confirmed['NTD']<2)]
conf_NTD12_lin = df_confirmed_lin[(df_confirmed_lin['NTD']>=1) & (df_confirmed_lin['NTD']<2)]
conf_NTD1 = df_confirmed[df_confirmed['NTD']<1]
conf_NTD1_lin = df_confirmed_lin[df_confirmed_lin['NTD']<1]

# Possible
poss_NTD2 = df_possible[df_possible['NTD']>=2]
poss_NTD2_lin = df_possible_lin[df_possible_lin['NTD']>=2]
poss_NTD12 = df_possible[(df_possible['NTD']>=1) & (df_possible['NTD']<2)]
poss_NTD12_lin = df_possible_lin[(df_possible_lin['NTD']>=1) & (df_possible_lin['NTD']<2)]
poss_NTD1 = df_possible[df_possible['NTD']<1]
poss_NTD1_lin = df_possible_lin[df_possible_lin['NTD']<1]

# Non
non_NTD2 = df_non[df_non['NTD']>=2]
non_NTD2_lin = df_non_lin[df_non_lin['NTD']>=2]
non_NTD12 = df_non[(df_non['NTD']>=1) & (df_non['NTD']<2)]
non_NTD12_lin = df_non_lin[(df_non_lin['NTD']>=1) & (df_non_lin['NTD']<2)]
non_NTD1 = df_non[df_non['NTD']<1]
non_NTD1_lin = df_non_lin[df_non_lin['NTD']<1]

# Filtrando por NTD Muestra completa ##
NTD2_lin = mgII[mgII['NTD']>=2]
NTD2=  logmgII[logmgII['NTD']>=2] 
NTD12_lin = mgII[(mgII['NTD']>=1) & (mgII['NTD']<2)]
NTD12 = logmgII[(logmgII['NTD']>=1) & (logmgII['NTD']<2)]
NTD1_lin = mgII[mgII['NTD']<1]
NTD1 = logmgII[logmgII['NTD']<1]

##Filtrado para objetos jetet##
df_Jet = logmgII[logmgII['LogJP2'] >0]
df_Jet_lin = mgII[mgII['JP2'] >0]


# ====================
# VARIABLES DE CORRELACIÓN
# ====================
correlation_vars = ['logNTD', 'logFWHM_vel', 'log_Ll', 'log_Lc', 'log_EW', 'logLbol', 'logMBH', 'logEddRate', 'logCI', 'LogJP2']  

# ====================
# FUNCIONES AUXILIARES
# ====================
def correlation_with_pvalues(df, method="pearson"):
    """ Devuelve matrices de correlación y p-values, mostrando solo la diagonal inferior. """
    corr_matrix = pd.DataFrame(np.ones((df.shape[1], df.shape[1])), 
                               columns=df.columns, index=df.columns)
    pval_matrix = pd.DataFrame(np.ones((df.shape[1], df.shape[1])), 
                               columns=df.columns, index=df.columns)

    for i in range(df.shape[1]):
        for j in range(i):  # Diagonal inferior
            x, y = df.iloc[:, i], df.iloc[:, j]
            valid_mask = x.notna() & y.notna()
            if valid_mask.sum() > 1:
                if method == "pearson":
                    corr, pval = pearsonr(x[valid_mask], y[valid_mask])
                elif method == "spearman":
                    corr, pval = spearmanr(x[valid_mask], y[valid_mask])
                else:
                    raise ValueError("Método no válido. Usa 'pearson' o 'spearman'.")
                corr_matrix.iloc[i, j] = corr
                pval_matrix.iloc[i, j] = pval

    return corr_matrix, pval_matrix

def plot_correlation_heatmaps(df, variables, alpha=0.05, titulo_base="Matriz de Correlaciones"):
    """ Calcula y visualiza matrices de correlación y p-values """
    titulo_archivo_base = re.sub(r'[<>:"/\\|?*]', '_', titulo_base.replace(' ', '_'))
    for method in ["pearson", "spearman"]:
        corr_matrix, pval_matrix = correlation_with_pvalues(df[variables], method=method)
        mask_pval = pval_matrix > alpha

        # Matriz de Correlaciones
        plt.figure(figsize=(10, 8))
        sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", fmt=".3f", linewidths=0.5,
                    mask=np.triu(np.ones_like(corr_matrix, dtype=bool)) | mask_pval,
                    cbar_kws={'label': 'Correlación'})
        plt.title(f"{titulo_base} ({method.capitalize()})  p<{alpha}")
        #plt.savefig(f"{titulo_archivo_base}_{method}_correlacion.png", dpi=300, bbox_inches='tight')
        plt.close()

        # Matriz de p-values
        plt.figure(figsize=(10, 8))
        sns.heatmap(pval_matrix, annot=True, cmap="coolwarm", fmt=".3f", linewidths=0.5,
                    mask=np.triu(np.ones_like(pval_matrix, dtype=bool)))
        plt.title(f"Matriz de p-values ({method.capitalize()})")
        #plt.savefig(f"{titulo_archivo_base}_{method}_pvalues.png", dpi=300, bbox_inches='tight')
        plt.close()

def extract_combined_correlations(df):
    """ Calcula correlaciones de Pearson y Spearman y devuelve resultados combinados """
    corr_p, pval_p = correlation_with_pvalues(df, method="pearson")
    corr_s, pval_s = correlation_with_pvalues(df, method="spearman")
    
    results = []
    for i in range(df.shape[1]):
        for j in range(i):  # Solo diagonal inferior
            Variable1 = df.columns[i]
            Variable2 = df.columns[j]
            
            # Pearson
            r_p = corr_p.iloc[i, j]
            pval_p_val = pval_p.iloc[i, j]
            
            # Spearman
            r_s = corr_s.iloc[i, j]
            pval_s_val = pval_s.iloc[i, j]
            
            results.append({
                "Variable1": Variable1,
                "Variable2": Variable2,
                "Pearson_P-value": pval_p_val,
                "Pearson_r": r_p,
                "Pearson_R²": r_p**2,
                "Spearman_P-value": pval_s_val,
                "Spearman_r": r_s,
                "Spearman_R²": r_s**2
            })
            
    return pd.DataFrame(results)

def clasificar_correlacion(row):
    """ Clasifica correlaciones en fuertes, débiles o no significativas -  """
    pval_pearson = row['Pearson_P-value']
    pval_spearman = row['Spearman_P-value']
    
    #Primer filtro
    valido_pearson = pval_pearson <= 0.05
    valido_spearman = pval_spearman <= 0.05
    
    # Siempre calcular r2_elegido con el mejor valor disponible
    if valido_pearson and valido_spearman:
        r2_elegido = max(row['Pearson_R²'], row['Spearman_R²'])
    elif valido_pearson:
        r2_elegido = row['Pearson_R²']
    elif valido_spearman:
        r2_elegido = row['Spearman_R²']
    else:
        # MODIFICACIÓN CLAVE: Usar el máximo R² aunque no sea significativo
        r2_elegido = max(row['Pearson_R²'], row['Spearman_R²'])
    
    error1 = row['%Error_var1']
    error2 = row['%Error_var2']
    error_elegido = max(error1, error2) if not (np.isnan(error1) or np.isnan(error2)) else np.nan
    
    # Manejar casos donde el error podría ser cero o NaN
    if np.isnan(error_elegido) or error_elegido == 0:
        sigmas = np.nan
    else:
        sigmas = r2_elegido / error_elegido
       
    # Clasificación basada en significancia estadística
    if not (valido_pearson or valido_spearman):
        return sigmas, "No_correlation"
    
    #Nuevo filtro R^2>0.6
    if (abs(row['Pearson_r']) < 0.59) and (abs(row['Spearman_r']) < 0.59):
        return sigmas, "No_correlation"
    
    if sigmas >= 2:
        return sigmas, "Strong_correlation"
    elif r2_elegido >= error_elegido:
        return sigmas, "Weak_correlation"
    else:
        return sigmas, "No_correlation"
    
    

# ====================
# FUNCIÓN PRINCIPAL DEL PIPELINE
# ====================
def pipeline_correlacion(df_log, df_lin, nombre_conjunto):
    """
    Realiza todo el pipeline de análisis de correlación para un subconjunto
    
    Parámetros:
    df_log (DataFrame): DataFrame con variables logarítmicas
    df_lin (DataFrame): DataFrame correspondiente con variables lineales
    nombre_conjunto (str): Nombre identificador del conjunto
    """
    
    # Sanear el nombre del conjunto para evitar caracteres inválidos en Windows
    nombre_conjunto_sanitizado = re.sub(r'[<>:"/\\|?*]', '_', nombre_conjunto)

    # 1. Calcular errores porcentuales
    df_lin = df_lin.copy()
    df_lin['%Err_FWHM_vel'] = df_lin['Err_FWHM_org_vel'] / df_lin['FWHM_orig_vel']
    df_lin['%Err_Lc'] = df_lin['Err_lc'] / df_lin['Lc']
    df_lin['%Err_Ll'] = df_lin['Err_Ll'] / df_lin['Ll']
    df_lin['%Err_EW'] = df_lin['Err_EW'] / df_lin['EW']
    df_lin['%Err_CI'] = df_lin['Err_CI'] / df_lin['CI']
    df_lin['%Err_NTD'] = df_lin['err_NTD'] / df_lin['NTD']
    df_lin['%Err_BHM'] = df_lin['Err_MBH'] / df_lin['MBH']
    df_lin['%Err_JP'] = df_lin['ErrJP2'] / df_lin['JP2']
    df_lin['%Err_Lbol'] = df_lin['Err_Lbol'] / df_lin['Lbol']
    df_lin['%Err_EddRate'] = df_lin['Err_EddRate'] / df_lin['EddRate']
    
    # 2. Calcular promedios de errores
    promedios = {
        col: np.mean(df_lin[col])
        for col in df_lin.columns if col.startswith('%Err')
    }
    
    # 3. Calcular correlaciones
    #df_corrs = extract_combined_correlations(df_log[correlation_vars])
    df_log_corr = df_log.copy()
    df_log_corr.loc[df_log_corr['LogJP2'] == 0, 'LogJP2'] = np.nan
    df_corrs = extract_combined_correlations(df_log_corr[correlation_vars])

    
    # 4. Mapear errores a las variables
    map_log_to_err = {
        'logFWHM_vel': '%Err_FWHM_vel',
        'log_Lc': '%Err_Lc',
        'log_Ll': '%Err_Ll',
        'log_EW': '%Err_EW',
        'logCI': '%Err_CI',
        'logNTD': '%Err_NTD',
        'logMBH': '%Err_BHM',
        'LogJP2': '%Err_JP',
        'logLbol': '%Err_Lbol',
        'logEddRate': '%Err_EddRate'
    }
    
    df_corrs['%Error_var1'] = df_corrs['Variable1'].map(lambda x: promedios.get(map_log_to_err.get(x, ''), np.nan))
    df_corrs['%Error_var2'] = df_corrs['Variable2'].map(lambda x: promedios.get(map_log_to_err.get(x, ''), np.nan))
    
    # 5. Clasificar correlaciones
    df_corrs[['Sigma', 'Tipo_correlacion']] = df_corrs.apply(
        lambda row: pd.Series(clasificar_correlacion(row)), axis=1
    )
    
    # 6. Graficar correlaciones
    carpeta_base = f"correlacionesB_{nombre_conjunto_sanitizado}"
    
    
    # Función modificada para graficar
    def graficar_correlaciones(df_corrs, df_datos, tipo="Strong_correlation", color="Purple", 
                               carpeta_base="correlaciones_por_variable", titulo_conjunto=""):
        """ Genera gráficas de dispersión para cada tipo de correlación """
        if not os.path.exists(carpeta_base):
            os.makedirs(carpeta_base)
            
        subset = df_corrs[df_corrs['Tipo_correlacion'] == tipo]
        
        for _, row in subset.iterrows():
            x = row['Variable1']
            y = row['Variable2']
            
            # Verificar pesos para intercambiar si es necesario
            peso_x = pesos.get(x, 0)
            peso_y = pesos.get(y, 0)
            if peso_y > peso_x:
                x, y = y, x
            
            # Crear carpeta para este par de variables (si no existe)
            par_variables = f"{x}_vs_{y}"
            carpeta_par = os.path.join(carpeta_base, par_variables)
            if not os.path.exists(carpeta_par):
                os.makedirs(carpeta_par)
                
            # Determinar marcador según tipo de correlación
            #if tipo == "Strong_correlation":
             #   marker_shape = 'o'
            #elif tipo == "Weak_correlation":
             #   marker_shape = '^'
            #else:
             #   marker_shape = 'x'
            
            plt.figure(figsize=(6, 6))
            
            # Graficar cada clase con su color correspondiente
            classes = df_datos['Class'].unique()
            
            # Mapea color y marcador por clase
            style_map = {
                'Confirmed-Blazar': {'color': 'green',  'marker': 'o'},  # círculo
                'Possible-Blazar':  {'color': 'orange', 'marker': '^'},  # triángulo
                'Non-Blazar':       {'color': 'red',    'marker': 'X'},  # X rellena (nota: 'X' mayúscula)
                }
            
            valid_mask = df_datos[x].notna() & df_datos[y].notna()

            # si alguno de los ejes es JP en log, excluye ceros (asegurando tipo numérico)
            if x == 'LogJP2':
                valid_mask &= (pd.to_numeric(df_datos[x], errors='coerce') != 0)
            if y == 'LogJP2':
                valid_mask &= (pd.to_numeric(df_datos[y], errors='coerce') != 0)
            
            for cls in classes:
                mask = (df_datos['Class'] == cls) & valid_mask
                style = style_map.get(cls, {'color': 'gray', 'marker': 'o'})
            
                plt.errorbar(
                    df_datos.loc[mask, x], 
                    df_datos.loc[mask, y], 
                    xerr=df_datos.loc[mask, f'Err{x}'] if f'Err{x}' in df_datos else None,  # ¡Filtrado!
                    yerr=df_datos.loc[mask, f'Err{y}'] if f'Err{y}' in df_datos else None,  # ¡Filtrado!
                    linestyle='none',
                    marker=style['marker'],
                    color=style['color'],
                    markerfacecolor=style['color'],
                    ecolor='lightgray',  # Color más suave para barras de error
                    capsize=0,
                    alpha=0.7,  
                    label=cls,
                    markeredgecolor='black',    # orilla negra
                    markeredgewidth=0.7,
                    )
            ax = plt.gca()  # para trabajar con el eje actual

            # Leyenda de símbolos
            legend_elements = [
                Line2D([0], [0], marker='o', color='w', markerfacecolor='green', markeredgecolor='black',
                       markersize=7, label='Confirmed'),
                Line2D([0], [0], marker='^', color='w', markerfacecolor='orange', markeredgecolor='black',
                       markersize=7, label='Possible'),
                Line2D([0], [0], marker='X', color='w', markerfacecolor='red', markeredgecolor='black',
                       markersize=7, label='Non')]
            
            # Eliminar NaNs para el ajuste
            #valid_mask = df_datos[x].notna() & df_datos[y].notna()
            valid_mask = df_datos[x].notna() & df_datos[y].notna()
            if x == 'LogJP2':
                valid_mask &= (df_datos[x] != 0)
            if y == 'LogJP2':
                valid_mask &= (df_datos[y] != 0)

            x_vals = df_datos.loc[valid_mask, x].values
            y_vals = df_datos.loc[valid_mask, y].values
            
            if tipo == "Strong_correlation" or tipo =="Weak_correlation" :
                coef = np.polyfit(x_vals, y_vals, deg=1)
                m, b = coef
                x_fit = np.linspace(min(x_vals), max(x_vals), 100)
                y_fit = m * x_fit + b
                plt.plot(x_fit, y_fit, linestyle='--', color='#4169E1', linewidth=1.5, label='Linear Fit', zorder=5)
            
            # Obtener valores de correlación
            r_valp = row['Pearson_r']
            r_vals = row['Spearman_r']
            #text = (f"$r_s$ = {r_vals:.2f}\n$r_p$ = {r_valp:.2f}\n$\sigma$ = {row['Sigma']:.2f}")
            text_stats = f"$r_s$ = {r_vals:.2f}\n$r_p$ = {r_valp:.2f}\n$\sigma$ = {row['Sigma']:.2f}"
            # --- Texto de estadísticas como entrada de leyenda ---
            stats_element = Line2D([], [], color='none', label=text_stats)

                # --- Combinar ambos en una sola leyenda ---
            leg = ax.legend(handles=legend_elements + [stats_element], loc='best', frameon=False)  # Quita el borde y el fondo
            leg.get_frame().set_alpha(0)  # Asegura fondo totalmente transparente

            
            #plt.gca().legend([text_stats], loc='best', handlelength=0, handletextpad=0, frameon=False)
            
            
            plt.xlabel(etiquetas_latex.get(x, x), fontsize=14)
            plt.ylabel(etiquetas_latex.get(y, y), fontsize=14)
            #plt.legend([],[], frameon=False)
            #plt.text(0.05, 0.95, text, transform=plt.gca().transAxes, verticalalignment='top', bbox=dict(boxstyle='round', alpha=0.5))
            
            plt.minorticks_on()
            plt.tick_params(axis='both', direction='in', which='both', top=True, right=True, labelsize=12)
            #plt.title(titulo_conjunto)
            
            nombre_archivo = f"{x}_vs_{y}_{tipo}_{titulo_conjunto}.png"
            nombre_archivo = re.sub(r'[<>:"/\\|?*]', '_', nombre_archivo)
            ruta = os.path.join(carpeta_par, nombre_archivo)
            plt.tight_layout()
            
            # "Título" NTD
            ntd_rango = titulo_conjunto.split('_')[-1]  
            texto_NTD = ""
            if 'NTD<1' in titulo_conjunto or '1_NTD' in titulo_conjunto:
                texto_NTD = "NTD < 1"
            elif 'NTD<2' in titulo_conjunto or '12' in titulo_conjunto:
                texto_NTD = r"1 ≤ NTD < 2"
            elif 'NTD_2' in titulo_conjunto or 'NTD≥2' in titulo_conjunto or 'NTD2' in titulo_conjunto:
                texto_NTD = r"NTD ≥ 2"

            if texto_NTD:
                at = AnchoredText(texto_NTD, loc='upper center', frameon=False, prop=dict(size=12))
                plt.gca().add_artist(at)

            
            #plt.savefig(ruta, dpi=300, bbox_inches='tight')
            plt.show()
            plt.close()
    
    # Llamar a la función de graficación para los tres tipos
   # graficar_correlaciones(
    #    df_corrs, df_log, 
     #   tipo="Strong_correlation", 
        #color="Green",
        #carpeta=os.path.join(carpeta_base, "strong"),
      #  titulo_conjunto=nombre_conjunto)
   # graficar_correlaciones(
   #     df_corrs, df_log, 
    #    tipo="Weak_correlation", 
        #color="Orange",
        #carpeta=os.path.join(carpeta_base, "weak"),
     #   titulo_conjunto=nombre_conjunto)
   # graficar_correlaciones(
    #    df_corrs, df_log, 
     #   tipo="No_correlation", 
        #color="Red",
        #carpeta=os.path.join(carpeta_base, "no"),
      #  titulo_conjunto=nombre_conjunto)
    
    return df_corrs

# ====================
# EJECUCIÓN DEL ANÁLISIS
# ====================
# df_corrs_full = pipeline_correlacion( df_log=logmgII, df_lin=mgII, nombre_conjunto="Muestra_completa")
# df_corrs_full.insert(0, "Clase", "All"); df_corrs_full.insert(1, "Rango_NTD", "All")

# df_corrs_NTD1=pipeline_correlacion(NTD1, NTD1_lin, "NTD1_complete_sample")  
# df_corrs_NTD1.insert(0, "Clase", "All"); df_corrs_NTD1.insert(1, "Rango_NTD", "NTD1")

# df_corrs_NTD12=pipeline_correlacion(NTD12, NTD12_lin, "NTD12_complete_sample")
# df_corrs_NTD12.insert(0, "Clase", "All"); df_corrs_NTD12.insert(1, "Rango_NTD", "NTD12")

# df_corrs_NTD2=pipeline_correlacion(NTD2, NTD2_lin, "NTD2_complete_sample")
# df_corrs_NTD2.insert(0, "Clase", "All"); df_corrs_NTD2.insert(1, "Rango_NTD", "NTD2")

# df_corrs_conf=pipeline_correlacion(df_confirmed, df_confirmed_lin, "Confirmed")
# df_corrs_conf.insert(0, "Clase", "Confirmed"); df_corrs_conf.insert(1, "Rango_NTD", "All")

# df_corrs_conf_NTD1=pipeline_correlacion(conf_NTD1, conf_NTD1_lin, "Confirmed_1_NTD")
# df_corrs_conf_NTD1.insert(0, "Clase", "Confirmed"); df_corrs_conf_NTD1.insert(1, "Rango_NTD", "NTD1")

# df_corrs_conf_NTD12 = pipeline_correlacion(df_log=conf_NTD12, df_lin=conf_NTD12_lin,nombre_conjunto="Confirmed_1<=NTD<2")
# df_corrs_conf_NTD12.insert(0, "Clase", "Confirmed"); df_corrs_conf_NTD12.insert(1, "Rango_NTD", "NTD12")

# df_corrs_conf_NTD2=pipeline_correlacion(conf_NTD2, conf_NTD2_lin, "Confirmed_NTD_2")
# df_corrs_conf_NTD2.insert(0, "Clase", "Confirmed"); df_corrs_conf_NTD2.insert(1, "Rango_NTD", "NTD2")

# df_corrs_poss=pipeline_correlacion(df_possible, df_possible_lin, "Possible_Blazars")
# df_corrs_poss.insert(0, "Clase", "Possible"); df_corrs_poss.insert(1, "Rango_NTD", "All")

# df_corrs_poss_NTD1=pipeline_correlacion(poss_NTD1, poss_NTD12_lin, "Possible_Blazars_1")
# df_corrs_poss_NTD1.insert(0, "Clase", "Possible"); df_corrs_poss_NTD1.insert(1, "Rango_NTD", "NTD1")

# df_corrs_poss_NTD12=pipeline_correlacion(poss_NTD12, poss_NTD12_lin, "Possible_Blazars_12")
# df_corrs_poss_NTD12.insert(0, "Clase", "Possible"); df_corrs_poss_NTD12.insert(1, "Rango_NTD", "NTD12")

# df_corrs_poss_NTD2=pipeline_correlacion(poss_NTD2, poss_NTD2_lin, "Possible_Blazars_2")
# df_corrs_poss_NTD2.insert(0, "Clase", "Possible"); df_corrs_poss_NTD2.insert(1, "Rango_NTD", "NTD2")

# df_corrs_non=pipeline_correlacion(df_non, df_non_lin, "Non_Blazar") 
# df_corrs_non.insert(0, "Clase", "Non"); df_corrs_non.insert(1, "Rango_NTD", "All")

# df_corrs_non_NTD1 = pipeline_correlacion(  df_log=non_NTD1,  df_lin=non_NTD1_lin,  nombre_conjunto="NonBlazar_NTD<1")
# df_corrs_non_NTD1.insert(0, "Clase", "Non"); df_corrs_non_NTD1.insert(1, "Rango_NTD", "NTD1")

# df_corrs_non_NTD12=pipeline_correlacion(non_NTD12, non_NTD12_lin, "Non-Blazar_12") 
# df_corrs_non_NTD12.insert(0, "Clase", "Non"); df_corrs_non_NTD12.insert(1, "Rango_NTD", "NTD12")

# df_corrs_non_NTD2=pipeline_correlacion(non_NTD2, non_NTD2_lin, "Non-Blazar_2") 
# df_corrs_non_NTD2.insert(0, "Clase", "Non"); df_corrs_non_NTD2.insert(1, "Rango_NTD", "NTD2")

# Resultados_correlaciones= pd.concat([df_corrs_full, df_corrs_NTD1,df_corrs_NTD12, df_corrs_NTD2, df_corrs_conf, df_corrs_conf_NTD1, df_corrs_conf_NTD12, df_corrs_conf_NTD2, df_corrs_poss, df_corrs_poss_NTD1, df_corrs_poss_NTD12, df_corrs_poss_NTD2, df_corrs_non, df_corrs_non_NTD1, df_corrs_non_NTD12, df_corrs_non_NTD2 ] , ignore_index=True)


etiquetas_columnas = {
    "Todos": "All",
    "NTD<1": r"NTD < 1",
    "1<=NTD<2": r"1 ≤ NTD < 2",
    "NTD>=2": r"NTD ≥ 2"}

etiquetas_filas = {
    "Todos": "All",
    "Confirmed-Blazar": "Confirmed",
    "Possible-Blazar": "Possible",
    "Non-Blazar": "Non"}

colores_por_clase = {
    "Confirmed-Blazar": "green",
    "Possible-Blazar": "orange",
    "Non-Blazar": "red"}

map_rango = {
        "Todos": "All",
        "NTD<1": "NTD1",
        "1<=NTD<2": "NTD12",
        "NTD>=2": "NTD2"
    }


style_by_type = {
    "Strong_correlation": {"label": "Strong", "bbox_fc": (0.75, 0.93, 0.75, 0.25)},  # verde suave
    "Weak_correlation":   {"label": "Weak",   "bbox_fc": (0.98, 0.88, 0.70, 0.25)},  # ámbar suave
    "No_correlation":    {"label": "None",   "bbox_fc": (0.85, 0.85, 0.85, 0.25)}   # gris suave
}

        

def graficar_comparativo_por_variables(df_log, nombre_conjunto, Resultados_correlaciones):
    """Genera una figura por cada par de variables con subplots 4x4 (clase vs NTD), ejes sincronizados"""

    def buscar_tipo_correlacion(clase_plot, rango_plot, var_x, var_y):
        """Devuelve dict con {label, bbox_fc} para la etiqueta a mostrar, o None si no hay match."""
        clase_df = etiquetas_filas.get(clase_plot, clase_plot)
        rango_df = map_rango.get(rango_plot, rango_plot)

        # Filtro por clase y rango
        df_sub = Resultados_correlaciones[
            (Resultados_correlaciones["Clase"] == clase_df) &
            (Resultados_correlaciones["Rango_NTD"] == rango_df)
        ]

        if df_sub.empty:
            return None

        # Match tolerante al orden (Variable1, Variable2) vs (var_x, var_y)
        m1 = (df_sub["Variable1"] == var_x) & (df_sub["Variable2"] == var_y)
        m2 = (df_sub["Variable1"] == var_y) & (df_sub["Variable2"] == var_x)
        df_match = df_sub[m1 | m2]

        if df_match.empty:
            return None

        tipo = df_match.iloc[0]["Tipo_correlacion"]
        return style_by_type.get(tipo, None)

    pares = list(combinations(correlation_vars, 2))

    # Clases y filtros
    clases = {
        "Todos": df_log,
        "Confirmed-Blazar": df_log[df_log["Class"] == "Confirmed-Blazar"],
        "Possible-Blazar": df_log[df_log["Class"] == "Possible-Blazar"],
        "Non-Blazar": df_log[df_log["Class"] == "Non-Blazar"]
    }

    carpeta_salida = f"comparativas_por_variable_{nombre_conjunto}"
    os.makedirs(carpeta_salida, exist_ok=True)

    for x, y in pares:
        # Reordenar ejes según pesos
        peso_x = pesos.get(x, 0)
        peso_y = pesos.get(y, 0)
        if peso_y > peso_x:
            x, y = y, x
            
        # Excluir NTD<1 si corresponde
        variables_excluyentes = {'logLbol', 'logEddRate', 'logMBH'}
        excluir_NTD_menor_1 = any(var in {x, y} for var in variables_excluyentes)

        if excluir_NTD_menor_1:
            rangos_NTD_actual = {
                "Todos": lambda df: df[df["NTD"] >= 1],
                "1<=NTD<2": lambda df: df[(df["NTD"] >= 1) & (df["NTD"] < 2)],
                "NTD>=2": lambda df: df[df["NTD"] >= 2]
            }
        else:
            rangos_NTD_actual = {
                "Todos": lambda df: df,
                "NTD<1": lambda df: df[df["NTD"] < 1],
                "1<=NTD<2": lambda df: df[(df["NTD"] >= 1) & (df["NTD"] < 2)],
                "NTD>=2": lambda df: df[df["NTD"] >= 2]
            }
            
        n_rows = len(clases)  # siempre 4
        n_cols = len(rangos_NTD_actual)  # 3 o 4 según el caso
        fig, axs = plt.subplots(n_rows, n_cols, figsize=(4*n_cols, 4*n_rows), sharex=True, sharey=True)
        plt.tight_layout(rect=[0.1, 0.05, 1, 1])
        fig.subplots_adjust(hspace=0.05, wspace=0.05)
        xlim_ref = None
        ylim_ref = None
        
        
        for i, (nombre_clase, df_clase) in enumerate(clases.items()):
            for j, (nombre_rango, filtro_rango) in enumerate(rangos_NTD_actual.items()):
                ax = axs[i, j]
                df_filtrado = filtro_rango(df_clase)

                if df_filtrado.empty or x not in df_filtrado or y not in df_filtrado:
                    ax.text(0.5, 0.5, 'Sin datos', ha='center', va='center', fontsize=10)
                    ax.set_xticks([])
                    ax.set_yticks([])
                    continue

                #valid_mask = df_filtrado[x].notna() & df_filtrado[y].notna()
                valid_mask = df_filtrado[x].notna() & df_filtrado[y].notna()
                if x == 'LogJP2':
                    valid_mask &= (df_filtrado[x] != 0)
                if y == 'LogJP2':
                    valid_mask &= (df_filtrado[y] != 0)

                x_vals = df_filtrado.loc[valid_mask, x]
                y_vals = df_filtrado.loc[valid_mask, y]

                for clase, color in colores_por_clase.items():
                    mask = (df_filtrado["Class"] == clase) & valid_mask
                    if mask.sum() == 0:
                        continue
                    ax.errorbar(
                        df_filtrado.loc[mask, x],
                        df_filtrado.loc[mask, y],
                        xerr=df_filtrado.loc[mask, f"Err{x}"] if f"Err{x}" in df_filtrado.columns else None,
                        yerr=df_filtrado.loc[mask, f"Err{y}"] if f"Err{y}" in df_filtrado.columns else None,
                        fmt='o',
                        color=color,
                        markeredgecolor='black',    # orilla negra
                        markeredgewidth=0.7,
                        ecolor='lightgray',
                        capsize=0,
                        alpha=0.7,
                        label=clase
                    )
                info = buscar_tipo_correlacion(nombre_clase, nombre_rango, x, y)
                
                # Ajuste lineal
                if info and info["label"] in ["Strong", "Weak"] and len(x_vals) >= 3:
                    coef = np.polyfit(x_vals, y_vals, 1)
                    x_fit = np.linspace(x_vals.min(), x_vals.max(), 100)
                    y_fit = np.polyval(coef, x_fit)
                    ax.plot(x_fit, y_fit, linestyle='--', color='blue', linewidth=1.5, zorder=5)

                # Guardar límites desde la celda [0,0] y aplicar al resto
                if i == 0 and j == 0:
                    xlim_ref = ax.get_xlim()
                    ylim_ref = ax.get_ylim()
                else:
                    if xlim_ref is not None:
                        ax.set_xlim(xlim_ref)
                    if ylim_ref is not None:
                        ax.set_ylim(ylim_ref)

                # Título de columna (solo primera fila)
                if i == 0:
                    ax.set_title(etiquetas_columnas.get(nombre_rango, nombre_rango), fontsize=24)

                # Etiqueta fila (solo primera columna)
                if j == 0:
                    etiqueta_fila = etiquetas_filas.get(nombre_clase, nombre_clase)
                    ax.set_ylabel(f"{etiqueta_fila}", fontsize=24 )
                
                #  escribir el tipo de correlación en la esquina superior izquierda ---
                
                if info is not None:
                    ax.text(
                        0.02, 0.98, info["label"],
                        transform=ax.transAxes,
                        ha='left', va='top',
                        fontsize=14, fontweight='bold',
                        bbox=dict(boxstyle="round,pad=0.2", fc=info["bbox_fc"], ec='none', alpha=0.8))
                    
                ax.tick_params(axis='both', labelsize=20)
                ax.minorticks_on()
                ax.tick_params(axis='both', which='both', direction='in', top=True, right=True)

        nombre_figura = f"{x}_vs_{y}_comparativa.png".replace("/", "_")
        fig.text(0.5, 0.04, etiquetas_latex.get(x, x), ha='center', va='center', fontsize=24)  # Eje X centrado abajo
        fig.text(0.04, 0.5, etiquetas_latex.get(y, y), ha='center', va='center', rotation='vertical', fontsize=24)  # Eje Y centrado a la izquierda
       # plt.savefig(os.path.join(carpeta_salida, nombre_figura), dpi=300, bbox_inches='tight')
        plt.show()
        plt.close()



#graficar_comparativo_por_variables(df_log=logmgII, nombre_conjunto="MgII", Resultados_correlaciones=Resultados_correlaciones)

#########A y AI
# ====================
# CONFIG LINEAL (A y AI)
# ====================

# Etiquetas para variables lineales (ajústalas a tu gusto)
etiquetas_latex_lin = {
    'A': r'$A$',
    'AI': r'$AI$',
    'FWHM_orig_vel': r'$\mathrm{FWHM}_{\mathrm{MgII}}$ [km s$^{-1}$]',
    'Ll': r'$L_{\mathrm{MgII}}$ [erg s$^{-1}$]',
    'Lc': r'$\lambda L_{\lambda\,3000\AA}$ [erg s$^{-1}$]',
    'EW': r'$\mathrm{EW}_{\mathrm{Mg\,II}}$ [$\AA$]',
    'MBH': r'$M_{\mathrm{BH}}\,[M_\odot]$',
    'EddRate': r'$\lambda_{\mathrm{Edd}}$',
    'Lbol': r'$L_{\mathrm{Bol}}$ [erg s$^{-1}$]',
    'NTD': r'NTD',
    'CI': r'$\mathrm{CI}_{\mathrm{MgII}}$',
    'JP2': r'$Q_{\mathrm{Jet}}$ [erg s$^{-1}$]',
}

# Mapeo a columnas de error en df_lin (usa solo si existen)
map_lin_to_err = {
    'FWHM_orig_vel': 'Err_FWHM_org_vel',
    'Lc': 'Err_lc',
    'Ll': 'Err_Ll',
    'EW': 'Err_EW',
    'CI': 'Err_CI',
    'NTD': 'err_NTD',
    'MBH': 'Err_MBH',
    'JP2': 'ErrJP2',
    'Lbol': 'Err_Lbol',
    'EddRate': 'Err_EddRate',
    'A': 'Err_A',     # opcional: si no existen, se ignoran
    'AI': 'Err_AI'
}

# Orden visual de ejes (lineal)
pesos_lin = {
    'Lc': 12, 'Ll': 11, 'Lbol': 13, 'FWHM_orig_vel': 9, 'EW': 8,
    'MBH': 15, 'EddRate': 14, 'NTD': 4, 'JP2': 10, 'CI': 7, 'A': 16, 'AI': 17
}

# Conjunto lineal completo; A y AI se plotean contra todo lo demás
correlation_vars_lin = ['A','AI','FWHM_orig_vel','Ll','Lc','EW','Lbol','MBH','EddRate','NTD','CI','JP2']

# Etiquetas y estilos ya definidos en tu script:
# - etiquetas_columnas, etiquetas_filas, colores_por_clase, style_by_type
# Si no los tienes arriba, reutiliza los que ya usas para el grid log.

# --------------------
# utilidades (re-usa las tuyas si ya existen)
# --------------------
def extract_combined_correlations_lin(df):
    """igual que tu extract_combined_correlations pero lineal"""
    corr_p, pval_p = correlation_with_pvalues(df, method="pearson")
    corr_s, pval_s = correlation_with_pvalues(df, method="spearman")
    rows=[]
    for i in range(df.shape[1]):
        for j in range(i):
            v1, v2 = df.columns[i], df.columns[j]
            r_p, pv_p = corr_p.iloc[i,j], pval_p.iloc[i,j]
            r_s, pv_s = corr_s.iloc[i,j], pval_s.iloc[i,j]
            rows.append({
                "Variable1": v1, "Variable2": v2,
                "Pearson_P-value": pv_p, "Pearson_r": r_p, "Pearson_R²": r_p**2,
                "Spearman_P-value": pv_s, "Spearman_r": r_s, "Spearman_R²": r_s**2
            })
    return pd.DataFrame(rows)

def pipeline_correlacion_lineal(df_lin, nombre_conjunto):
    """Calcula y clasifica correlaciones (lineales) para A/AI y el resto."""
    df_use = df_lin.copy()

    # calcular promedios de errores % si te sirven para 'sigmas'; si no, NaN
    promedios = {}
    for var, errcol in map_lin_to_err.items():
        if errcol in df_use.columns and var in df_use.columns and df_use[var].notna().any():
            # porcentaje relativo
            with np.errstate(divide='ignore', invalid='ignore'):
                perc = df_use[errcol] / df_use[var]
            promedios[errcol] = np.nanmean(perc.replace([np.inf, -np.inf], np.nan).values)

    # correlaciones sobre variables disponibles
    vars_presentes = [v for v in correlation_vars_lin if v in df_use.columns]
    df_corrs = extract_combined_correlations_lin(df_use[vars_presentes])

    # mapear errores a var1/var2 (como en tu pipeline)
    def err_pct(var):
        errcol = map_lin_to_err.get(var, '')
        return promedios.get(errcol, np.nan)

    df_corrs['%Error_var1'] = df_corrs['Variable1'].map(err_pct)
    df_corrs['%Error_var2'] = df_corrs['Variable2'].map(err_pct)

    # clasificar (re-usa tu clasificar_correlacion)
    df_corrs[['Sigma','Tipo_correlacion']] = df_corrs.apply(
        lambda r: pd.Series(clasificar_correlacion(r)), axis=1
    )
    return df_corrs

def _asymmetry_percent(df_subset, pivot_var, valid_mask):
    """Devuelve (pct_neg, pct_pos, n) usando el signo de A o AI en el subset."""
    if pivot_var not in df_subset.columns:
        return None, None, 0
    vals = df_subset.loc[valid_mask, pivot_var].astype(float)
    vals = vals.dropna()
    # Ignorar exactamente cero
    count_neg = (vals < 0).sum()
    count_pos = (vals > 0).sum()
    n = count_neg + count_pos
    if n == 0:
        return None, None, 0
    pct_neg = 100.0 * count_neg / n
    pct_pos = 100.0 * count_pos / n
    return pct_neg, pct_pos, n



# --------------------
# grid comparativo (lineal) para A y AI
# --------------------
def graficar_comparativo_A_AI_lineal(df_lin, nombre_conjunto, Resultados_correlaciones_lin):
    """
    Genera cuadrículas 4x4 o 3x4 para (A vs *), (AI vs *) en variables lineales.
    """
    # filas (clases)
    clases = {
        "Todos": df_lin,
        "Confirmed-Blazar": df_lin[df_lin["Class"] == "Confirmed-Blazar"],
        "Possible-Blazar": df_lin[df_lin["Class"] == "Possible-Blazar"],
        "Non-Blazar": df_lin[df_lin["Class"] == "Non-Blazar"]
    }

    # variables que EXCLUYEN NTD<1 -> 3 columnas
    variables_excluyentes_lin = {'Lbol', 'EddRate', 'MBH'}

    # helper: buscar tipo correlación en Resultados
    def buscar_tipo(clase_plot, rango_plot, var_x, var_y):
        clase_df = etiquetas_filas.get(clase_plot, clase_plot)
        map_rango = {"Todos":"All", "NTD<1":"NTD1", "1<=NTD<2":"NTD12", "NTD>=2":"NTD2"}
        rango_df = map_rango.get(rango_plot, rango_plot)

        df_sub = Resultados_correlaciones_lin[
            (Resultados_correlaciones_lin["Clase"] == clase_df) &
            (Resultados_correlaciones_lin["Rango_NTD"] == rango_df)
        ]
        if df_sub.empty:
            return None
        m1 = (df_sub["Variable1"] == var_x) & (df_sub["Variable2"] == var_y)
        m2 = (df_sub["Variable1"] == var_y) & (df_sub["Variable2"] == var_x)
        hit = df_sub[m1 | m2]
        if hit.empty:
            return None
        tipo = hit.iloc[0]["Tipo_correlacion"]
        return style_by_type.get(tipo, None)

    # carpeta de salida
    carpeta_salida = f"comparativas_A_AI_{nombre_conjunto}"
    os.makedirs(carpeta_salida, exist_ok=True)

    # pivotes: A y AI
    pivotes = [v for v in ['A','AI'] if v in df_lin.columns]
    otros = [v for v in correlation_vars_lin if v not in pivotes and v in df_lin.columns]

    for pivot in pivotes:
        for var in otros:
            # mantener orden usando pesos_lin
            x, y = pivot, var
            if pesos_lin.get(y, 0) > pesos_lin.get(x, 0):
                x, y = y, x

            # definir columnas según exclusión NTD<1
            excluir = (x in variables_excluyentes_lin) or (y in variables_excluyentes_lin)
            if excluir:
                rangos = {
                    "Todos": lambda d: d[d["NTD"] >= 1],
                    "1<=NTD<2": lambda d: d[(d["NTD"] >= 1) & (d["NTD"] < 2)],
                    "NTD>=2": lambda d: d[d["NTD"] >= 2],
                }
            else:
                rangos = {
                    "Todos":   lambda d: d,
                    "NTD<1":   lambda d: d[d["NTD"] < 1],
                    "1<=NTD<2":lambda d: d[(d["NTD"] >= 1) & (d["NTD"] < 2)],
                    "NTD>=2":  lambda d: d[d["NTD"] >= 2],
                }

            n_rows, n_cols = len(clases), len(rangos)
            fig, axs = plt.subplots(n_rows, n_cols, figsize=(4*n_cols, 4*n_rows), sharex=True, sharey=True)
            fig.subplots_adjust(hspace=0.05, wspace=0.05)
            plt.tight_layout(rect=[0.1, 0.05, 1, 1])

            xlim_ref = ylim_ref = None

            for i, (nombre_clase, df_c) in enumerate(clases.items()):
                for j, (nombre_rango, filtro) in enumerate(rangos.items()):
                    ax = axs[i, j]
                    df_f = filtro(df_c)

                    if df_f.empty or x not in df_f.columns or y not in df_f.columns:
                        ax.text(0.5, 0.5, 'Sin datos', ha='center', va='center', fontsize=10)
                        ax.set_xticks([]); ax.set_yticks([])
                        continue

                    valid = df_f[x].notna() & df_f[y].notna()
                    # Si JP2 está en x o y, excluye ceros
                    if x == 'JP2': valid &= (pd.to_numeric(df_f[x], errors='coerce') != 0)
                    if y == 'JP2': valid &= (pd.to_numeric(df_f[y], errors='coerce') != 0)

                    # error bars si existen columnas de error
                    xerr_col = map_lin_to_err.get(x, '')
                    yerr_col = map_lin_to_err.get(y, '')
                    xerr = df_f.loc[valid, xerr_col] if xerr_col in df_f.columns else None
                    yerr = df_f.loc[valid, yerr_col] if yerr_col in df_f.columns else None

                    # plot por clase real (colores)
                    for clase, color in colores_por_clase.items():
                        mask = (df_f["Class"] == clase) & valid
                        if mask.sum() == 0: 
                            continue
                        ax.errorbar(
                            df_f.loc[mask, x], df_f.loc[mask, y],
                            xerr=(df_f.loc[mask, xerr_col] if xerr_col in df_f.columns else None),
                            yerr=(df_f.loc[mask, yerr_col] if yerr_col in df_f.columns else None),
                            fmt='o', color=color, markeredgecolor='black', markeredgewidth=0.7,
                            ecolor='lightgray', capsize=0, alpha=0.7, label=clase
                        )

                    info = buscar_tipo(nombre_clase, nombre_rango, x, y)
                    x_vals = df_f.loc[valid, x].values
                    y_vals = df_f.loc[valid, y].values

                    if info and info["label"] in ["Strong","Weak"] and len(x_vals) >= 3:
                        coef = np.polyfit(x_vals, y_vals, 1)
                        x_fit = np.linspace(x_vals.min(), x_vals.max(), 100)
                        y_fit = np.polyval(coef, x_fit)
                        ax.plot(x_fit, y_fit, linestyle='--', linewidth=1.5, color='blue', zorder=5)

                    if i == 0 and j == 0:
                        xlim_ref, ylim_ref = ax.get_xlim(), ax.get_ylim()
                    else:
                        if xlim_ref is not None: ax.set_xlim(xlim_ref)
                        if ylim_ref is not None: ax.set_ylim(ylim_ref)

                    if i == 0:
                        ax.set_title(etiquetas_columnas.get(nombre_rango, nombre_rango), fontsize=24)
                    if j == 0:
                        ax.set_ylabel(etiquetas_filas.get(nombre_clase, nombre_clase), fontsize=24)

                    #if info is not None:
                     #   ax.text(0.02, 0.98, info["label"], transform=ax.transAxes,
                      #          ha='left', va='top', fontsize=14, fontweight='bold',
                       #         bbox=dict(boxstyle="round,pad=0.2", fc=info["bbox_fc"], ec='none', alpha=0.8))
                       
                    # === Porcentajes Blue/Red de asimetría según A o AI ===
                    # Detectar variable pivot (A o AI) dentro del par (x,y)
                    pivot_var = 'A' if 'A' in (x, y) else ('AI' if 'AI' in (x, y) else None)
                    if pivot_var is not None:
                        pct_neg, pct_pos, n_tot = _asymmetry_percent(df_f, pivot_var, valid)
                        if n_tot > 0:
                            # Dos renglones, cada uno con color distinto (azul/rojo)
                            ax.text(0.25, 0.98, f"B={pct_neg:.0f}% ",
                                    transform=ax.transAxes, ha='right', va='top',
                                    fontsize=12, color='navy',
                                    bbox=dict(boxstyle="round,pad=0.2", fc=(1,1,1,0.6), ec='none'))
                            ax.text(0.90, 0.98, f"R={pct_pos:.0f}% ",
                                    transform=ax.transAxes, ha='right', va='top',
                                    fontsize=12, color='tab:red',
                                    bbox=dict(boxstyle="round,pad=0.2", fc=(1,1,1,0.6), ec='none'))
                       
                    ax.minorticks_on()
                    ax.tick_params(axis='both', which='both', direction='in', top=True, right=True, labelsize=20)

            nombre_fig = f"{x}_vs_{y}_LINEAL_comparativa.png".replace("/", "_")
            fig.text(0.5, 0.04, etiquetas_latex_lin.get(x, x), ha='center', va='center', fontsize=24)
            fig.text(0.04, 0.5, etiquetas_latex_lin.get(y, y), ha='center', va='center', rotation='vertical', fontsize=24)
            #plt.savefig(os.path.join(carpeta_salida, nombre_fig), dpi=300, bbox_inches='tight')
            plt.show()
            plt.close()

# ====================
# ARMADO DE Resultados (lineal) y LLAMADAS
# ====================

# 1) Resultados por subconjunto (
df_lin_full = mgII_2gaus
df_lin_conf = mgII_2gaus[mgII_2gaus['Class'] == 'Confirmed-Blazar']
df_lin_poss = mgII_2gaus[mgII_2gaus['Class'] == 'Possible-Blazar']
df_lin_non =  mgII_2gaus[mgII_2gaus['Class'] == 'Non-Blazar']


# Rangos NTD (lineal)
NTD1_lin = df_lin_full[df_lin_full['NTD'] < 1]
NTD12_lin = df_lin_full[(df_lin_full['NTD'] >= 1) & (df_lin_full['NTD'] < 2)]
NTD2_lin = df_lin_full[df_lin_full['NTD'] >= 2]

# Confirmed por NTD
conf_NTD1_lin = df_lin_conf[df_lin_conf['NTD'] < 1]
conf_NTD12_lin = df_lin_conf[(df_lin_conf['NTD'] >= 1) & (df_lin_conf['NTD'] < 2)]
conf_NTD2_lin = df_lin_conf[df_lin_conf['NTD'] >= 2]

# Possible por NTD
poss_NTD1_lin = df_lin_poss[df_lin_poss['NTD'] < 1]
poss_NTD12_lin = df_lin_poss[(df_lin_poss['NTD'] >= 1) & (df_lin_poss['NTD'] < 2)]
poss_NTD2_lin = df_lin_poss[df_lin_poss['NTD'] >= 2]

# Non por NTD
non_NTD1_lin = df_lin_non[df_lin_non['NTD'] < 1]
non_NTD12_lin = df_lin_non[(df_lin_non['NTD'] >= 1) & (df_lin_non['NTD'] < 2)]
non_NTD2_lin = df_lin_non[df_lin_non['NTD'] >= 2]

# 2) Calcula correlaciones lineales por subconjunto
def _mk(df, clase, rango):
    out = pipeline_correlacion_lineal(df, f"{clase}_{rango}")
    out.insert(0, "Clase", clase); out.insert(1, "Rango_NTD", rango)
    return out

res_lin = []
res_lin += [_mk(df_lin_full, "All", "All")]
res_lin += [_mk(NTD1_lin, "All", "NTD1"), _mk(NTD12_lin, "All", "NTD12"), _mk(NTD2_lin, "All", "NTD2")]

res_lin += [_mk(df_lin_conf, "Confirmed", "All"),
            _mk(conf_NTD1_lin, "Confirmed", "NTD1"),
            _mk(conf_NTD12_lin, "Confirmed", "NTD12"),
            _mk(conf_NTD2_lin, "Confirmed", "NTD2")]

res_lin += [_mk(df_lin_poss, "Possible", "All"),
            _mk(poss_NTD1_lin, "Possible", "NTD1"),
            _mk(poss_NTD12_lin, "Possible", "NTD12"),
            _mk(poss_NTD2_lin, "Possible", "NTD2")]

res_lin += [_mk(df_lin_non, "Non", "All"),
            _mk(non_NTD1_lin, "Non", "NTD1"),
            _mk(non_NTD12_lin, "Non", "NTD12"),
            _mk(non_NTD2_lin, "Non", "NTD2")]

Resultados_correlaciones_lin = pd.concat(res_lin, ignore_index=True)

# 3) Llamada única: genera TODAS las cuadrículas 4x4 o 3x4 para (A vs *), (AI vs *)
graficar_comparativo_A_AI_lineal(df_lin=mgII, nombre_conjunto="MgII_LINEAL", 
                                 Resultados_correlaciones_lin=Resultados_correlaciones_lin)

# ==========================
# GRÁFICAS INDIVIDUALES (A y AI) - LINEAL
# ==========================
def graficar_individuales_A_AI_lineal(df_lin, Resultados_correlaciones_lin, nombre_conjunto):
    """
    Genera gráficas individuales (una imagen por par) para (A vs *), (AI vs *) en modo lineal.
    Crea subcarpetas por Clase/Rango y por par de variables.
    - Usa colores por clase.
    - Barras de error si existen columnas de error.
    - Ajuste lineal solo si Tipo_correlacion es Strong/Weak en Resultados_correlaciones_lin.
    - Omite etiqueta 'None'.
    - Respeta exclusión de NTD<1 si hay MBH/EddRate/Lbol en el par.
    """

    # --- Config ---
    pivotes = [v for v in ['A', 'AI'] if v in df_lin.columns]
    otros   = [v for v in correlation_vars_lin if v not in pivotes and v in df_lin.columns]
    variables_excluyentes_lin = {'Lbol', 'EddRate', 'MBH'}

    # Mapa de rangos → filtros
    filtros_rango_completo = {
        "All":   lambda d: d,
        "NTD1":  lambda d: d[d["NTD"] < 1],
        "NTD12": lambda d: d[(d["NTD"] >= 1) & (d["NTD"] < 2)],
        "NTD2":  lambda d: d[d["NTD"] >= 2],
    }
    filtros_rango_sin_NTD1 = {
        "All":   lambda d: d[d["NTD"] >= 1],
        "NTD12": lambda d: d[(d["NTD"] >= 1) & (d["NTD"] < 2)],
        "NTD2":  lambda d: d[d["NTD"] >= 2],
    }

    # Clases disponibles (coinciden con Resultados_correlaciones_lin)
    clases = {
        "All": df_lin,
        "Confirmed": df_lin[df_lin["Class"] == "Confirmed-Blazar"],
        "Possible":  df_lin[df_lin["Class"] == "Possible-Blazar"],
        "Non":       df_lin[df_lin["Class"] == "Non-Blazar"],
    }

    # Ayuda para encontrar el tipo de correlación (Strong/Weak/None) para este subset y par
    def buscar_tipo(clase_df, rango_df, x, y):
        df_sub = Resultados_correlaciones_lin[
            (Resultados_correlaciones_lin["Clase"] == clase_df) &
            (Resultados_correlaciones_lin["Rango_NTD"] == rango_df)
        ]
        if df_sub.empty:
            return None
        m1 = (df_sub["Variable1"] == x) & (df_sub["Variable2"] == y)
        m2 = (df_sub["Variable1"] == y) & (df_sub["Variable2"] == x)
        hit = df_sub[m1 | m2]
        if hit.empty:
            return None
        tipo = hit.iloc[0]["Tipo_correlacion"]
        return style_by_type.get(tipo, None)  # {'label': 'Strong'|'Weak'|'None', 'bbox_fc': (..)}

    # Carpeta base
    carpeta_base = f"individuales_A_AI_{nombre_conjunto}"
    os.makedirs(carpeta_base, exist_ok=True)

    # Mapa de nombres “bonitos” para subcarpetas
    nombre_rango_map = {"All":"All", "NTD1":"NTD<1", "NTD12":"1<=NTD<2", "NTD2":"NTD>=2"}

    for pivot in pivotes:
        for var in otros:
            # Orden por pesos para consistencia visual en los nombres de archivo
            x, y = pivot, var
            if pesos_lin.get(y, 0) > pesos_lin.get(x, 0):
                x, y = y, x

            # Definir si excluimos NTD<1 (3 columnas) o no (4 columnas)
            excluir = (x in variables_excluyentes_lin) or (y in variables_excluyentes_lin)
            filtros_rangos = filtros_rango_sin_NTD1 if excluir else filtros_rango_completo

            # Por cada Clase y Rango, genera una gráfica
            for clase_nombre, df_c in clases.items():
                for rango_nombre, filtrar in filtros_rangos.items():

                    # Subcarpetas por clase y rango
                    # --- Nombre seguro para carpeta ---
                    rango_legible = nombre_rango_map[rango_nombre]
                    rango_seguro = (
                        rango_legible
                        .replace("<=", "LE")
                        .replace(">=", "GE")
                        .replace("<", "LT")
                        .replace(">", "GT")
                        .replace("=", "")
                        .replace(" ", "")
                    )
                    clase_segura = clase_nombre.replace(" ", "_")
                    
                    carpeta_sub = os.path.join(
                        carpeta_base,
                        f"{clase_segura}_{rango_seguro}",
                        f"{x}_vs_{y}"
                    )
                    os.makedirs(carpeta_sub, exist_ok=True)

                    os.makedirs(carpeta_sub, exist_ok=True)

                    df_f = filtrar(df_c).copy()
                    if df_f.empty or x not in df_f.columns or y not in df_f.columns:
                        continue

                    # Máscara de válidos + excluir 0 en JP2
                    valid = df_f[x].notna() & df_f[y].notna()
                    if x == 'JP2':
                        valid &= (pd.to_numeric(df_f[x], errors='coerce') != 0)
                    if y == 'JP2':
                        valid &= (pd.to_numeric(df_f[y], errors='coerce') != 0)

                    if valid.sum() == 0:
                        continue

                    # Error bars si existen
                    xerr_col = map_lin_to_err.get(x, '')
                    yerr_col = map_lin_to_err.get(y, '')
                    xerr = df_f.loc[valid, xerr_col] if xerr_col in df_f.columns else None
                    yerr = df_f.loc[valid, yerr_col] if yerr_col in df_f.columns else None

                    plt.figure(figsize=(6, 6))
                    ax = plt.gca()

                    # Scatter por clase real con colores
                    for clase_real, color in colores_por_clase.items():
                        mask = (df_f["Class"] == clase_real) & valid
                        if mask.sum() == 0:
                            continue
                        plt.errorbar(
                            df_f.loc[mask, x],
                            df_f.loc[mask, y],
                            xerr=(df_f.loc[mask, xerr_col] if xerr_col in df_f.columns else None),
                            yerr=(df_f.loc[mask, yerr_col] if yerr_col in df_f.columns else None),
                            fmt='o',
                            color=color,
                            markeredgecolor='black',
                            markeredgewidth=0.7,
                            ecolor='lightgray',
                            capsize=0,
                            alpha=0.7,
                            label=clase_real
                        )

                    # Ajuste lineal solo si Strong/Weak
                    info = buscar_tipo(clase_nombre, rango_nombre, x, y)
                    x_vals = df_f.loc[valid, x].values
                    y_vals = df_f.loc[valid, y].values
                    if info and info["label"] in ["Strong", "Weak"] and len(x_vals) >= 3:
                        m, b = np.polyfit(x_vals, y_vals, 1)
                        xx = np.linspace(x_vals.min(), x_vals.max(), 100)
                        yy = m*xx + b
                        ax.plot(xx, yy, linestyle='--', linewidth=1.5, color='blue', zorder=5)
                        
                                        # === Porcentajes Blue/Red de asimetría según A o AI ===
                    pivot_var = 'A' if 'A' in (x, y) else ('AI' if 'AI' in (x, y) else None)
                    if pivot_var is not None:
                        pct_neg, pct_pos, n_tot = _asymmetry_percent(df_f, pivot_var, valid)
                        if n_tot > 0:
                            ax.text(0.98, 0.98, f"Blue={pct_neg:.0f}% ",
                                    transform=ax.transAxes, ha='right', va='top',
                                    fontsize=12, color='royalblue',
                                    bbox=dict(boxstyle="round,pad=0.2", fc=(1,1,1,0.6), ec='none'))
                            ax.text(0.02, 0.98, f"Red={pct_pos:.0f}% ",
                                    transform=ax.transAxes, ha='right', va='top',
                                    fontsize=12, color='tab:red',
                                    bbox=dict(boxstyle="round,pad=0.2", fc=(1,1,1,0.6), ec='none'))
                        

                    # Etiquetas y estilo (sin mostrar 'None')
                    plt.xlabel(etiquetas_latex_lin.get(x, x), fontsize=14)
                    plt.ylabel(etiquetas_latex_lin.get(y, y), fontsize=14)
                    ax.minorticks_on()
                    ax.tick_params(axis='both', which='both', direction='in', top=True, right=True, labelsize=12)

                    # Etiqueta de tipo de correlación (solo Strong/Weak)
                    if info is not None and info["label"] in ["Strong", "Weak"]:
                        ax.text(
                            0.02, 0.98, info["label"],
                            transform=ax.transAxes, ha='left', va='top',
                            fontsize=12, fontweight='bold',
                            bbox=dict(boxstyle="round,pad=0.2", fc=info["bbox_fc"], ec='none', alpha=0.8)
                        )

                    # Título pequeño con clase y rango
                    titulo = f"{clase_nombre} | {nombre_rango_map[rango_nombre]}"
                    ax.set_title(titulo, fontsize=13)

                    # Leyenda compacta
                    handles, labels = ax.get_legend_handles_labels()
                    if handles:
                        ax.legend(frameon=False, fontsize=10, loc='best')

                    # Guardado
                    nombre_png = f"{x}_vs_{y}_{clase_nombre}_{rango_nombre}.png".replace("/", "_")
                    plt.tight_layout()
                    #plt.savefig(os.path.join(carpeta_sub, nombre_png), dpi=300, bbox_inches='tight')
                    plt.close()

# ==========================
# LLAMADA (usa mgII_2gaus)
# ==========================
# Asegúrate de que ya construiste `Resultados_correlaciones_lin` con mgII_2gaus como df base.
graficar_individuales_A_AI_lineal(
    df_lin=mgII_2gaus, 
    Resultados_correlaciones_lin=Resultados_correlaciones_lin, 
    nombre_conjunto="MgII_2gaus_LINEAL"
)


# Configuración de estilo
# -----------------------------
plt.style.use('default')  # o 'seaborn-v0_8-whitegrid' si prefieres
plt.rcParams.update({
    'font.family': 'serif',           # Fuente con estilo académico
    'mathtext.fontset': 'stix',
    'font.size': 12,
    'axes.labelsize': 14,
    'axes.titlesize': 15,
    'axes.linewidth': 1.2,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'grid.alpha': 0.3,
    'grid.linestyle': '--',
    'figure.dpi': 300,
})

prom_A=mgII_2gaus['A'].mean()
prom_AI=mgII_2gaus['AI'].mean()
prom_K=mgII_2gaus['CI'].mean()

prom_err_A=mgII_2gaus['Err_A'].mean()
prom_err_AI=mgII_2gaus['Err_AI'].mean()
prom_err_K=mgII_2gaus['Err_CI'].mean()



def Hist_As(datos, bines, name, x_name, nom_arch):
    # Calcular porcentajes
    total = len(datos)
    B = (datos < 0).sum() / total * 100
    R = (datos > 0).sum() / total * 100

    
    plt.figure(figsize=(6, 6))
    counts, edges, patches = plt.hist(datos, bins=bines, edgecolor='black', linewidth=0.8)
    for patch, left, right in zip(patches, edges[:-1], edges[1:]):
        center = (left + right) / 2
        if center < 0:
            patch.set_facecolor('#0056ED')  # azul
        else:
            patch.set_facecolor('red')  # rojo
    plt.xlabel(x_name)
    plt.ylabel("n")
    #plt.title(name)
    plt.tick_params(axis='both', which='major', length=6, width=1.2, direction='in', top=True, right=True)
    plt.tick_params(axis='both', which='minor', length=3, width=1.0, direction='in', top=True, right=True)
    #plt.minorticks_on()
    plt.grid(True, which='major', linestyle='--', linewidth=0.6, alpha=0.3)
    plt.grid(True, which='minor', linestyle=':', linewidth=0.4, alpha=0.2)
    ymax = plt.gca().get_ylim()[1]  # valor superior del eje y
    plt.text(-0.25, ymax * 0.9, f"B={B:.0f}%", color='#4C72B0', fontsize=13, fontweight='bold', ha='center')
    plt.text( 0.25, ymax * 0.9, f"R={R:.0f}%", color='#C44E52', fontsize=13, fontweight='bold', ha='center')

    plt.tight_layout()
    #plt.savefig(nom_arch, dpi=300, bbox_inches='tight')
    plt.show()

bins1 = np.arange(-0.4, 0.4 + 0.05, 0.05)
Hist_As(mgII_2gaus['A'], bins1, "All", "A", "Histograma_A.png")
Hist_As(mgII_2gaus['AI'], bins1, " All", "AI", "Histograma_AI.png")


binsk=np.arange(0.0, 0.5 + 0.06, 0.06)

plt.figure(figsize=(6,6))
plt.hist(mgII_2gaus['CI'], bins=binsk, color="#D32F87", edgecolor='black' )
plt.ylabel("n")
plt.xlabel("CI")
centers=(binsk[:-1] + binsk[1:]) / 2
plt.xticks(centers)
plt.xticks(binsk)
plt.tick_params(axis='both', which='major', length=6, width=1.2, direction='in', top=True, right=True)
plt.tick_params(axis='both', which='minor', length=3, width=1.0, direction='in', top=True, right=True)
#plt.minorticks_on()
plt.grid(True, which='major', linestyle='--', linewidth=0.6, alpha=0.3)
plt.grid(True, which='minor', linestyle=':', linewidth=0.4, alpha=0.2)
plt.tight_layout()
#plt.savefig("Histograma_CI.png", dpi=300, bbox_inches='tight')
plt.show()


